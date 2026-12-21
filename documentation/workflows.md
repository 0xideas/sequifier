# Getting started and workflows

## Train your first forecast on CPU

Use Python 3.10 or later (3.x) on macOS or Linux. In a fresh virtual environment,
run the following commands from the directory where you want to create `demo`.
The example generates ten short sequences locally and uses all three YAML files
from `sequifier make` unchanged.

```bash
python -m pip install sequifier
sequifier make demo
cd demo
python - <<'PYTHON'
import csv
import math

with open("data/events.csv", "w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(["sequenceId", "itemPosition", "value"])
    for sequence in range(10):
        for position in range(100):
            writer.writerow([sequence, position, math.sin((position + sequence) / 10)])
PYTHON
sequifier plan preprocess
sequifier preprocess
sequifier train
sequifier infer
head outputs/predictions/forecast/part-000.csv
sequifier visualize-training forecast
```

| Stage | What to check |
| --- | --- |
| `preprocess` | `data/events/metadata.json` records fitted transforms and the train, validation and test split paths. |
| `train` | `configs/train.yaml` already references that metadata. Phase `fit` uses 48 inputs and one future position per 49-item window, minimizes squared error and evaluates on validation data. The selected model is `models/forecast.pt`. |
| `infer` | `configs/infer.yaml` selects the recorded test split. Each prediction row identifies the sequence and target position. Expect one prediction per eligible model window here, not one per CSV input row. |
| `visualize-training` | Open `outputs/visualization/forecast-training-visualization.html` to compare training and validation loss. |

### Adapt the example to your data

- Keep integer `sequenceId` and `itemPosition` columns. For ordinary flat data,
  start positions at zero within each sequence and increment by one. Keep
  timestamps in a separate feature. Declare integer measurements in `real_columns`
  when their magnitudes matter.
- The default `between_sequence` split holds out whole sequences. Three splits
  need at least three independent sequences. Keep related sequences together with
  `groupId`. For one long series, set `split_method: within_sequence` in
  `configs/preprocess.yaml` to hold out later positions.
- If you rename `value`, update `selected_columns`, `real_columns`, the model
  interface's input and target lists, and the phase loss key. Changing the input
  basename can also change the default metadata path.
- To forecast fresh rows, replace the entire `input` block in `configs/infer.yaml`
  with `input: {layout: raw, path: data/new.csv}`. Keep the model and set
  `run: {inference_name: fresh}` to save a separate result. The model supplies
  the fitted transforms. See `sequifier docs infer` for window and output options.

## How does it work?

Sequifier has three main stages, preprocessing, training, and inference. Each is configurable via a config file, that specifies the data layout and structure and the other attributes that you want from your model.

You can go from multivariate sequence data, images and/or video to a model that ingests such data, and emits either multivariate sequence data (but not images/video) or embeddings, in a few commands.

Through configuration, most modern architectural variants such as RoPE, GQA, SwiGLU, and RMSNorm are supported. The ambition is to follow the frontier when industrial-grade implementations become available.

You can train the transformer using supervised losses, imitation learning, or reinforcement learning algorithms such as implicit Q learning (IQL), direct preference optimization (DPO), proximal policy optimization (PPO) or group relative policy optimization (GRPO).


### Data Formats

A `sequenceId` identifies one ordered history. Each `itemPosition` is a step
within that history. Temporal features can include real measurements,
categorical values, collections of child rows and image or video frames.
The interface defines how to encode and combine those features. For example,
a depth encoder can summarize the items in a basket at a single checkout event.

Static features such as an account type have one value per sequence. For
tabular static conditioning, supply a separate table keyed by `sequenceId`
and select its features on the model interface. The model prepends the
resulting representation to each window for that sequence.

### Target Variables

Prediction heads support categorical and real targets. Images and video
serve as inputs. Use `task: embedding` to extract learned representations
or `task: policy` for action selection from a policy-bound interface.

## Commands

| Command | Purpose |
| --- | --- |
| `make` | Create a new sequifier project with config templates. |
| `preprocess` | Prepare windows, indexed datasets or policy data, or reuse fitted transforms. |
| `train` | Train supervised models or ordered imitation learning, IQL, PPO, DPO and GRPO policy phases. |
| `infer` | Generate predictions, probabilities, embeddings, or policy actions and rollouts. |
| `hyperparameter-search` | Use Optuna to find optimal configurations across multiple training runs. |
| `visualize-training` | Generate interactive HTML plots from structured training metrics. |
| `plan` | Preview a run or inspect its recorded dependencies. |
| `purge` | Remove the recorded outputs of one config or all existing project configs. |
| `docs` | Print the complete manual or one topic. Use `sequifier docs --help` for the list. |

For `preprocess`, `train`, `infer`, and `hyperparameter-search`, put the config path
immediately after the command, as in `sequifier train experiment.yaml --seed 42`.
Omit it to load `configs/<command>.yaml` from the current directory.

Run `sequifier purge configs/train.yaml` to remove outputs owned by that config,
including files at previous destinations. Purge checks each file's identity
and retains the publication history. Use `plan --affected-by` to inspect consumers. Reading a
shared dataset gives the consumer no ownership of it. Run `sequifier purge --global`
from the project directory to purge outputs of configs that still exist in the project.

Use `sequifier COMMAND --help` for arguments. Put `--debug` before the command
to see tracebacks, for example `sequifier --debug train`. For recovery and file
ownership see `sequifier docs artifacts`. For configuration examples and field
locations see `sequifier docs ownership`.

The following guides cover each stage in detail.

- [canonical configuration names](./configs/naming.md)
- [preprocess documentation](./configs/preprocess.md)
- [train documentation](./configs/train.md)
- [policy training](./policy-learning.md), including imitation learning, IQL, DPO, GRPO and [online PPO](./policy-learning.md#ppo-and-grpo)
- [infer documentation](./configs/infer.md)
- [hyperparameter-search documentation](./configs/hyperparameter-search.md)
- [visualize-training documentation](./commands/visualize-training.md)


## Structure of a Sequifier Project

The scaffold creates `configs/`, `data/`, `scripts/` and `.gitignore`. Other directories appear as you run commands.

```text
YOUR_PROJECT_NAME/
├── configs/
│   ├── preprocess.yaml
│   ├── train.yaml
│   └── infer.yaml
├── data/
│   └── (Place your CSV/Parquet files here)
├── .sequifier/artifacts.sqlite3  (project catalog)
├── models/
├── checkpoints/
├── outputs/
│   ├── embeddings/
│   ├── predictions/
│   │   └── <model>/probabilities/
│   └── visualization/
├── logs/
├── state/ (created when hyperparameter search runs)
└── scripts/
```

Run commands from the project root. The config argument is relative to the working directory. Most paths inside YAML are relative to `run.project_root`, which defaults to the working directory. A search resolves `base_config_path` beside the search YAML.

Within YOUR_PROJECT_NAME, you can also add other folders for additional steps, such as `notebooks` or `scripts` for pre- or postprocessing, and `analysis`, `visualizations` or `evals` for files you generate in other, manual steps.

### Previewing work

Run `sequifier plan` from the project directory for an overview. It scans
`.yaml` and `.yml` files recursively under `configs/`, identifies stages by
their settings, and follows recorded producers. Each entry gets one line with
its stage, planned action and reason. Shared fragments are checked through the
entries that include them. Search configs show completed or pruned trials
against the configured budget.

The summary counts configs that are up to date, need work or are blocked, and
lists search studies separately. A blocked config gives the command exit code
1 after it has reported the other configs. Use `sequifier plan --strict` to
include file metadata changes or `sequifier plan --project-root ./experiment`
to inspect another project.

Use the same config and overrides for a preview and its corresponding command.

```console
sequifier plan preprocess configs/preprocess.yaml
sequifier plan train configs/train.yaml
sequifier plan infer configs/infer.yaml
```

A plan reads the current inputs and publications. It names the work and its reason, or prints `no work` when the request is already satisfied. Running the top-level command checks again before executing.

By default, each stage compares its effective settings and the project-relative paths and kinds of its inputs and outputs. A newly published Sequifier artifact at the same path can invalidate a consumer. External inputs use path and kind by default. Adding or removing a file selected by a reader changes the input set. Raw CSV and Parquet readers scan recursively. Training and inference read prepared folders according to the selected split manifest.

Use `--strict` to compare file size, modification time and, in the same workspace and filesystem, device, inode and change time. An ordinary skip preserves the producing observations. A copied project can reuse its results in strict mode when file sizes and modification times are preserved. Keep external files reachable by their recorded relative routes.

Use `sequifier plan infer configs/infer.yaml --global --strict` to check the full lineage of an inference request, including changes to raw input files. `--global` also works with `plan preprocess` and `plan train`. The plan looks up each input's producing config in the project catalog, previews each producer once, and lists producers before their consumers. Each preview uses the comparison flags and command-line overrides accepted by that stage. If preprocessing needs work, the plan marks dependent training and inference commands for rerun even when their immediate inputs still match. For finished models and inference outputs, it also indicates when execution requires `--replace`.

After an upgrade, a changed numerical default produces a warning with the old and new values. Use `--apply-new-defaults` to run with the new values. Both flags work on execution commands and on either side of the stage name in a plan.

```console
sequifier plan --strict infer
sequifier plan train --apply-new-defaults
sequifier preprocess --strict
```

Training can start fresh after input changes, continue from a compatible checkpoint, or recreate a missing export from saved weights. Phase budgets are upper bounds when early stopping is enabled. An explicitly required checkpoint must be compatible. Preprocessing fits and writes its splits together. Inference publishes complete result sets and starts a fresh attempt after an interruption.

Reusing a prepared dataset or resuming training preserves the recorded seed. For repeatable inference, supply a numeric seed. Repeating a completed training request reports the existing model. Appending phases or changing only the export settings can trigger further work. Use `sequifier plan train CONFIG_PATH --replace` to preview replacement, then `sequifier train CONFIG_PATH --replace` to replace the finished run and train again while retaining checkpoint history. To keep both results, give the replicate its own model name and distinct output paths.

Inference publishes a result directory per model or a manifest for rollout. Give `run.inference_name` a distinct value to keep several results for one model. Use `sequifier plan infer CONFIG_PATH --replace` to preview replacement and `sequifier infer CONFIG_PATH --replace` to publish the newly computed result.

### Finding downstream consumers

Use `--affected-by` with a file or a dataset directory. Paths are relative to the project root, which defaults to the current directory.

```console
sequifier plan --affected-by data/events.csv
sequifier plan --affected-by models/forecast.pt --project-root ./experiment
```

The project catalog lives at `.sequifier/artifacts.sqlite3` under `run.project_root`.
Each completed preprocessing, training or inference publication has an ID, its
producing settings, and the versions of inputs it observed. Config files and
their fragments are inputs. Relative paths in the catalog can reach external
destinations. Copy the catalog with the project to preserve its history.

`--affected-by` starts with all recorded uses of a path or directory, then
follows the specific versions consumed downstream. Each inference request selects one artifact. Use the publication ID from
the listing to restrict a query to one generation. Historical publications
remain queryable after replacement or purge.

```console
sequifier plan --lineage models/forecast.pt
sequifier plan --lineage models/forecast.pt --publication PUBLICATION_ID
sequifier plan --affected-by data/events/train --publication PUBLICATION_ID
```

`--lineage` starts with the latest recorded publication at the requested path,
or the selected publication, and follows its inputs upstream. Raw inputs have
filesystem observations. Sequifier-produced inputs can also name a producer.

Models, checkpoints, prepared data and reports stay at their configured paths.
Preprocessing and inference stage outputs before publishing them. Replacement switches the completed output set and retires its previous files. The project catalog stores lineage and input observations. A failed operation can be invoked again.

## Key Features

### Optimisation Objectives

#### Causal Modelling

Predict the values the target variables take at the next `itemPosition`. The generalisation of "next-token prediction".

#### Final-value Causal Modelling

In final-value causal models, the final value of each target variable within the subsequence is projected back in time as target. The idea is that the sequence of events leading up to the final value is a continuous accrual of evidence for an outcome, with the final value being the resolution. For example, the sequence of clicks through an online shop are in search of a product, and the product that is actually purchased at the end is the resolution.

#### Next-occurrence Causal Modelling

Next-occurrence causal modelling is a generalisation of final-value causal modelling: instead of taking the last value of each target variable as target, it takes the next value at a position where another categorical variable matches a criterion value as target. To illustrate this, final-value causal modelling is equivalent to next-occurrence causal modelling where the criterion variable is 'is_last', which is '0' up to the last position, where it is '1', and the criterion value is '1'. The values at the last position are projected 'back' across the subsequence, only now, we also have the option to use a different criterion variable, set it to '1' at multiple locations, and train the model to predict 'next relevant event', rather than just 'last event'.

#### BERT Model

Masks for BERT-style training are sampled from a distribution that is parametrized in the training config, and applies with sampled span lengths to several adjacent `itemPositions`, up to a configured "mask-budget". Masked values are replaced either with a mask token, a random sample, or left unchanged (in which case it operates as a mask on losses only). Per-target variable masking is currently not supported.

### Training Algorithms

Sequifier supports supervised learning, where conventional supervised losses are applied to individual real-valued and categorical target variables separately and then aggregated, as well as imitation learning and several reinforcement learning algorithms, including implicit Q learning, direct preference optimisation, proximal policy optimisation and group relative policy optimisation.

### Outputs

#### Predictions

For causal models, predictions consist in `prediction_length` output values per target variable and input window.

#### Autoregressive Generation

Use `generation_steps` for repeated model predictions when predicted values can supply the next temporal inputs. For external inputs, use a forecast rollout with explicit bindings and an environment adapter. Static features stay fixed. For forecast generation, use `target_offset: 1` and `prediction_length: 1`.

#### Probabilities

Probabilities can be output for categorical target variables and are returned as one row per target variable per `itemPosition`, with the categories to which each probability applies in the columns.

#### Embeddings

Embeddings can be exported per `itemPosition`, and are configurable: by default the activations of the last core model layer are exported, but other layers can be used when set in  `run.export.embedding.layers`. If multiple layers are specified, the activations from the named layers are concatenated and output as one large embedding. Each row of output embeddings is an `itemPosition` for a given sequence, and the columns are the positions in the embedding space.


### Model Architecture Elements

#### Causal Decoding of Target Variables

By default, sequifier decodes the global latent state into target variables in parallel, and independently from each other. The sampled value of one target variable has no influence on the probability distribution of any other target variable. A causal decoder head changes this: the target variables are predicted one by one, and the materialised value for a target variable conditions all subsequent target variable predictions for that `itemPosition`.

#### Temporal Convolution

Inspired by order book transformer (TransLOB), sequifier includes the ability to apply convolutions across variables and across `itemPositions` (but not both at the same time). This is the only mechanism which breaks the atomicity of the `itemPosition` primitive: values of a given input variable across `itemPositions` are passed through a small convolutional neural network, and thereby the earlier values are "mixed into" the latent representation of a given `itemPosition`. For early `itemPositions`, the sequence is padded with zeros.

#### Hashing

Inspired by work in transaction foundation models, sequifier provides two mechanisms to reduce the cardinality of a categorical variable: bucketing and hashing. These can be applied sequentially. Bucketing aggregates rare values, defined as either outside the top N most frequent values, or having a frequency below K, into a single value, or applies single-hashing to them.

Hashing has two implementations, that sit in different places: single-hashing occurs in preprocessing and isn't reversible. This is unavoidable, for if the cardinality of the variable is to be reduced, collisions will happen by definition. Multi-hashing, where each value is hashed multiple times, and each distinct input value is mapped to a unique *combination* of hash values. This uniqueness is enforced by sequifier, and enables reconstruction of the original value during inference. During training, the configured losses apply to the hash values, rather than the original domain.


### Multi-Part Datasets

Multi-part datasets let a model train on separately preprocessed data with
distinct metadata configs. Parts must share the schema, categorical mappings,
normalization policy, `max_target_offset`, per-split window widths, alignment
settings, dtypes, and file/folder storage form. Set `metadata_config_path` to
the first part's metadata when preprocessing later parts to reuse its fitted
category and normalization meanings.

### Composable Configs

Between different training runs and hyperparameter searches, a lot of configuration can get duplicated, and it becomes hard to follow what differentiates them and where they overlap. One approach to address this is to create different config fragments, and compose them into full training and hyperparameter tuning configurations using separate 'top-level' configs, and assemble the fragments by listing them as value in `additional_config_paths`. Fragments can contribute disjoint nested fields, while duplicate fields, recursive fragment inclusion, and repeated files are rejected; command-line overrides are applied after composition.

### Distributed Training

Sequifier supports distributed training using torch `DistributedDataParallel` and `FullyShardedDataParallel`. For distributed supervised training with materialized windows, write sharded output with `merge_output: false`. `write_format: pt` is the recommended file format; sharded `parquet` and indexed data are also supported.

For the full guide on how to configure a distributed run, check the [multi-GPU training guide](./training/multi-gpu-training.md).
