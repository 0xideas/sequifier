
## How does it work?

Sequifier has three main stages, preprocessing, training, and inference. Each is configurable via a config file, that specifies the data layout and structure and the other attributes that you want from your model.

You can go from multivariate sequence data, images and/or video to a model that ingests such data, and emits either multivariate sequence data (but not images/video) or embeddings, in a few commands.

Through configuration, most modern architectural variants such as RoPE, GQA, SwiGLU, and RMSNorm are supported. The ambition is to follow the frontier when industrial-grade implementations become available.

You can train the transformer using supervised losses, imitation learning, or reinforcement learning algorithms such as implicit Q learning (IQL), direct policy optimization (DPO), proximal policy optimization (PPO) or group relative policy optimization (GRPO).


### Data Formats

The core modelling primitive is the `itemPosition`: it represents the unit of the sequence that the core model learns to represent. At each `itemPosition` value, each input variable is projected into a latent space, and these are concatenated and ingested into the core model. An input variable can be real-valued, discrete/categorical, a uni- or multivariate sequence itself (this type is ingested using `structured input`), or an image (or equivalently, a frame from a video). Real-valued variables are passed to a fixed position in the core model, or transformed through a single neural layer, discrete variables are projected to an embedding space, sequences are fed through a small transformer model, and images are ingested through a ResNet model, which has either frozen weights from a separate training run, or is newly initialized. This is a high-level overview, with many of the specifics configurable.

The second modelling primitive is the `static variable`. It is a variable which is either real-valued or categorical, and is embedded separately from the variables that vary with `itemPosition` - they stay constant across a whole individual sequence, and vary only between sequences. Each static variable is embedded separately and these embeddings are concatenated. This joint embedding for all static variables is prepended to the sequence of `itemPosition`-variant embeddings, and treated as the "first" token for any window based on that sequence.

### Target Variables

Sequifier currently supports categorical and real-valued target variables, but not images (sequences will be supported, but aren't yet). This is because training generative models for video outputs requires modelling approaches that are not supported by sequifier, and the recommendation is to use other frameworks that are specialised in the development of such models.


## Commands

| Command | Purpose |
| --- | --- |
| `make` | Create a new sequifier project with config templates. |
| `preprocess` | Convert input data into fixed-length subsequences. |
| `train` | Train supervised models or ordered imitation learning, IQL, PPO, DPO and GRPO policy phases. |
| `infer` | Generate predictions, probabilities, embeddings, or policy actions and rollouts. |
| `hyperparameter-search` | Use Optuna to find optimal configurations across multiple training runs. |
| `visualize-training` | Generate interactive HTML plots from structured training metrics. |
| `plan` | Preview a run or inspect its recorded dependencies. |
| `purge` | Remove the recorded outputs of one config or all existing project configs. |
| `docs` | Print the consolidated documentation, or the guide for `train`, `preprocess`, or `infer`. |

For `preprocess`, `train`, `infer`, and `hyperparameter-search`, put the config path
immediately after the command, as in `sequifier train experiment.yaml --seed 42`.
Omit it to load `configs/<command>.yaml` from the current directory.

Run `sequifier purge configs/train.yaml` to remove outputs owned by that config,
including files at previous destinations. Purge checks each file's identity
and retains the publication history. Use `plan --affected-by` to inspect consumers. Reading a
shared dataset gives the consumer no ownership of it. Run `sequifier purge --global`
from the project directory to purge outputs of configs that still exist in the project.

Run `sequifier docs` for all documentation, or `sequifier docs train`, `sequifier docs preprocess`, or `sequifier docs infer` for one command guide.

The processing and visualization commands have dedicated documentation pages:

- [canonical configuration names](./documentation/configs/naming.md)
- [preprocess documentation](./documentation/configs/preprocess.md)
- [train documentation](./documentation/configs/train.md)
- [policy training](./documentation/policy-learning.md), including imitation learning, IQL, DPO, GRPO and [online categorical PPO](./documentation/policy-learning.md#online-categorical-ppo)
- [infer documentation](./documentation/configs/infer.md)
- [hyperparameter-search documentation](./documentation/configs/hyperparameter-search.md)
- [visualize-training documentation](./documentation/commands/visualize-training.md)


## Structure of a Sequifier Project

Sequifier is designed with a specific folder structure in mind:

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
│   ├── embeddings(?)
│   ├── predictions(?)
│   ├── probabilities(?)
│   └── visualization/
├── logs/
├── state/ (created when hyperparameter search runs)
└── scripts/
```

The `sequifier` commands should typically be run in the project root.

Within YOUR_PROJECT_NAME, you can also add other folders for additional steps, such as `notebooks` or `scripts` for pre- or postprocessing, and `analysis`, `visualizations` or `evals` for files you generate in other, manual steps.

### Complete Example of Training and Inferring a Transformer Model

Once you have your data in the input format described above, you can train a transformer model in a couple of steps:

1. **Install sequifier.** Create and activate an environment with Python >=3.10, then run:

   ```console
   pip install sequifier
   ```

2. **Create a project.** Generate a project folder with config templates in its `configs` subfolder:

   ```console
   sequifier make YOUR_PROJECT_NAME
   ```

3. **Add your data.** Change into the `YOUR_PROJECT_NAME` folder and place a CSV with `sequenceId`, `itemPosition` and a numeric `value` column at `data/events.csv`. For another schema, adjust the preprocessing columns and the model interface.

4. **Preprocess the data.** Run:

   ```console
   sequifier preprocess
   ```

5. **Reference the generated metadata.** Preprocessing outputs metadata at `configs/metadata_configs/[INPUT BASENAME].json`. Reference that file from `datasets.<dataset>.sources.<source>.metadata_config_path` in `train.yaml`. Inference uses `input.metadata_config_path` or the selected artifact metadata.

6. **Configure and train the model.** Adapt `train.yaml` with your transformer hyperparameters, then run:

   ```console
   sequifier train
   ```

7. **Configure inference.** The scaffold selects the final model at `models/forecast.pt` and the prepared test data. To use different inputs or another export, select a different `input.split` or specify `input.path`, and set `artifact.paths` in `infer.yaml`. See [inference configuration](./documentation/configs/infer.md).

   **GPU ONNX inference:** `run.execution.device: cuda` requires `onnxruntime-gpu` built for
   your CUDA and cuDNN versions. The CPU-only `onnxruntime` package does not
   provide `CUDAExecutionProvider`.

8. **Run inference.** Run:

   ```console
   sequifier infer
   ```

9. **Find your predictions.** They are written to `[PROJECT ROOT]/outputs/predictions/[EXPORTED_MODEL_BASENAME]/part-000.[FORMAT]`, for example `outputs/predictions/your-model-best-3/part-000.csv`.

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

By default, each stage compares its effective settings and the project-relative paths and kinds of its inputs and outputs. A newly published Sequifier artifact at the same path can invalidate a consumer. External inputs use path and kind by default. Adding or removing a file selected by a reader changes the input set. Raw CSV and Parquet readers scan recursively, prepared inference folders use the selected top-level format, and training follows the selected split manifest.

Use `--strict` to compare file size, modification time and, in the same workspace and filesystem, device, inode and change time. An ordinary skip preserves the producing observations. A copied project can reuse its results in strict mode when file sizes and modification times are preserved. Keep external files reachable by their recorded relative routes.

Use `sequifier plan infer configs/infer.yaml --global --strict` to check the full lineage of an inference request, including changes to raw input files. `--global` also works with `plan preprocess` and `plan train`. The plan looks up each input's producing config in the project catalog, previews each producer once, and lists producers before their consumers. Each preview uses the comparison flags and command-line overrides accepted by that stage. If preprocessing needs work, the plan marks dependent training and inference commands for rerun even when their immediate inputs still match. For finished models and inference outputs, it also indicates when execution requires `--replace`.

After an upgrade, a changed numerical default produces a warning with the old and new values. Use `--apply-new-defaults` to run with the new values. Both flags work on execution commands and on either side of the stage name in a plan.

```console
sequifier plan --strict infer
sequifier plan train --apply-new-defaults
sequifier preprocess --strict
```

Training can start fresh after input changes, continue from a compatible checkpoint, or recreate a missing export from saved weights. Phase budgets are upper bounds when early stopping is enabled. An explicitly required checkpoint must be compatible. Preprocessing fits and writes its splits together. Inference can finish an interrupted publication from staged files.

A random seed is retained across retries of the same computation. If the finished model already exists, both training commands stop and show its path. Use `sequifier plan train CONFIG_PATH --replace` to preview replacement, then `sequifier train CONFIG_PATH --replace` to purge that config's outputs and train again. To keep both results, give the replicate its own model name and distinct output paths.

Inference stops when a complete output set already exists. For a matching run with missing files, it can repair the incomplete publication. Give `run.inference_name` a new value to keep separate generated output directories for the same model. Use `sequifier plan infer CONFIG_PATH --replace` to preview a config-scoped purge and `sequifier infer CONFIG_PATH --replace` to execute it and rerun inference.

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
follows the specific versions consumed downstream. A multi-model inference
run records which model produced each output part. Use the publication ID from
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
Destination locks live in adjacent `.sequifier-locks/` directories. Interrupted
preprocessing and inference keep local journals and staged files. On completion
their journal holds the catalog publication ID. The catalog commits the receipt,
dependencies and pending receipt delivery together so an interrupted delivery
can finish when the destination is next opened.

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

Sequifier supports supervised learning, where conventional supervised losses are applied to individual real-valued and categorical target variables separately and then aggregated, as well as imitation learning and several reinforcement learning algorithms, including implicit Q learning, direct policy optimisation, proximal policy optimisation and group relative policy optimisation.

### Outputs

#### Predictions

For causal models, predictions consist in `prediction_length` output values per target variable and input window.

#### Autoregressive Generation

For autoregressive inference, either all the input variables must also be target variables, or those inputs that aren't target variables must be derivable from target variables, through a simulator or something like it. The derivation logic must be integrated into inference through the forecast rollout adapter. The `prediction_length` must be set to 1.

#### Probabilities

Probabilities can be output for categorical target variables and are returned as one row per target variable per `itemPosition`, with the categories to which each probability applies in the columns.

#### Embeddings

Embeddings can be exported per `itemPosition`, and are configurable: by default the activations of the last core model layer are exported, but other layers can be used when set in  `embedding_layer_names`. If multiple layers are specified, the activations from the named layers are concatenated and output as on large embedding. Each row of output embeddings is an `itemPosition` for a given sequence, and the columns are the positions in the embedding space.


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

Sequifier supports distributed training using torch `DistributedDataParallel` and `FullyShardedDataParallel`. To make use of multi gpu support, the preprocessing step must write sharded output with `merge_output: false`. `write_format: pt` is the recommended file format; sharded `parquet` is also supported but currently considered beta for distributed training.

For the full guide on how to configure a distributed run, check the [multi-GPU training guide](./documentation/training/multi-gpu-training.md).
