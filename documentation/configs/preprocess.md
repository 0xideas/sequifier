# Preprocess Command Guide

Choose the operation by the data you have and what you want to do next.
Use `sequifier docs workflows` for a complete CPU example.

| Goal | Configuration | Result |
| --- | --- | --- |
| Fit transforms and train a supervised model | Omit `operation`. Use `storage: windows` (default). | Materialized split files and `metadata.json` |
| Share observations across supervised and policy phases | Omit `operation`. Set `storage: indexed` and `output_path`. | Indexed Parquet data with named splits in `dataset.json` |
| Import recorded demonstrations | `operation: import_sequences` | Raw sequence table and manifest |
| Fit or reuse a policy's transforms and split its data | `operation: prepare_policy` | Indexed policy dataset |
| Prepare new inputs without refitting | `operation: prepare_inference` with either `model_path` or `metadata_config_path` | `dataset.json#predict` in the output directory |
| Extract fitted metadata from a policy model | `operation: export_metadata` | JSON file |

The main field tables describe supervised preparation. The operation-specific
examples below show which fields to supply for other routes.

## Usage

```console
sequifier preprocess configs/preprocess.yaml
```

For example, save this as `configs/preprocess.yaml` for a single long series.
The input CSV must have integer `sequenceId` and `itemPosition` columns and a
numeric `value`. Use consecutive positions starting at zero. This example holds
out later positions for validation and test.

```yaml
preprocessing_data_path: data/events.csv
selected_columns: [value]
real_columns: [value]
split_method: within_sequence
splits:
  train: {fraction: 0.8, window_length: 49}
  validation: {fraction: 0.1, window_length: 49}
  test: {fraction: 0.1, window_length: 49}
```

Split order matters. Sequifier fits transforms on the first split by default.
Use `between_sequence` to measure performance on unseen sequences instead.
Supply enough distinct sequences or groups to populate every split.

## CLI Overrides

Values passed on the command line override the YAML before validation.
Use only settings supported by the selected operation. For example,
`import_sequences` and `export_metadata` accept `run.project_root` but
have no seed or worker settings.

| Flag | Overrides / Action |
| :--- | :--- |
| `--run` | Merge a YAML mapping into `run`, for example `--run '{execution: {data_loading: {num_workers: 2}}}'` for window preparation. |
| `--seed` | Integer run seed, or `random` to draw a fresh seed for each new build. Affects `between_sequence` split assignment. |
| `--preprocessing-data-path` | Overrides `preprocessing_data_path`. For `import_sequences` and `prepare_policy`, replaces the configured source location while preserving feature bindings. A committed sequence manifest supplies its own encoding and episode boundaries. |
| `--storage` | Select `windows` or `indexed` for supervised preparation. |
| `--output-path` | Override the destination of the selected operation. |
| `--selected-columns` | Overrides `selected_columns` with a space-separated list. Use `None` to process all columns. |

## Composable Configuration Files

A preprocessing entry config may set `additional_config_paths` to a list of non-empty strings or `null`. Relative paths
resolve against the entry config's `run.project_root`; absolute paths are used
directly. Fragments are direct only and cannot include further fragments. They
may share nested containers when their child fields are disjoint, but duplicate
fields are errors. CLI values override the completed file composition.

## Configuration Fields

The configuration is defined in a YAML file (e.g., `preprocess.yaml`). Below are the available fields, their requirements, and their functions.

### 1\. File System & Input/Output

| Field | Type | Mandatory | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `run.project_root` | `str` | No | `.` | The root directory of your Sequifier project. Usually `.` |
| `additional_config_paths` | `list[str]` or `null` | No | `null` | Direct complementary YAML fragments. Relative paths resolve against `run.project_root`; recursive composition and duplicate fields are rejected. |
| `preprocessing_data_path` | `str` | **Yes** | - | Path to the raw input file or folder. Files in a folder can list the same columns in different orders, including when a sequence spans files. |
| `static_data_path` | `str` | No | `null` | Separate CSV or Parquet table with exactly one row per `sequenceId`. Preprocessing selects the rows for the source sequences and writes one processed row for each of those IDs. |
| `static_categorical_columns` | `list[str]` | No | `[]` | Static columns to treat as categorical when their source dtype would not make that intent clear. |
| `static_real_columns` | `list[str]` | No | `[]` | Static numeric columns to treat as real valued, including integer measurements. |
| `read_format` | `str` | No | `sequence` for a `.json` manifest, otherwise `csv` | Input format (`csv`, `parquet` or `sequence`). An explicit format takes precedence over the filename. |
| `write_format` | `str` | No | `parquet` | Format of output data (`csv`, `parquet`, `pt`). |
| `storage` | `str` | No | `windows` | Select materialized `windows` or an `indexed` sequence store. |
| `output_path` | `str` | For indexed storage | `data/[NAME]` for windows | Directory for the dataset, metadata and any static or media indexes. |
| `merge_output` | `bool` | No | `true` | Whether to merge split files into single files or keep them sharded. |


> **Important Constraint on `write_format`:**
>
>   * If `write_format` is **`pt`** (PyTorch tensors), `merge_output` must be **`false`**.
>   * If `write_format` is **`parquet`**, `merge_output` can be **`false`** or **`true`**.
>   * If `write_format` is **`csv`**, `merge_output` must be **`true`**.
> These combinations apply to materialized windows. Use `merge_output: false` for distributed training on those windows. Indexed storage writes Parquet shards separately.

Install `sequifier[csv]` to write materialized CSV windows. This extra
provides the `csvstack` command used to merge worker outputs. Reading CSV
inputs and writing CSV predictions do not require the extra.

For flat CSV or Parquet inputs, a sequence can span files. Within each file,
the `itemPosition` values for a given `sequenceId` must form one contiguous
range after sorting. The ranges must join without gaps or overlaps. For
example, positions `0, 1` in one file and `2, 3` in another are valid.
Splitting the same sequence into `0, 2` and `1, 3` fails validation.

Sequifier reads CSV `sequenceName` and `groupId` values as text. For example,
`001` stays distinct from `1` even when every label in a file contains only
digits. A shared `groupId` keeps sequences in the same `between_sequence`
split across input files.

An explicit `static_data_path` supplies the static features and takes precedence
over recorded features in a sequence manifest. Sequence names and groups still
come from the recording. When either static role list is provided, the two lists
together select the static features. Otherwise the available features are inferred. The static table may reside in the sequence input folder; it is
excluded from sequence-file discovery. Each selected sequence needs one row. Additional sequence IDs are ignored. Its `sequenceId` column must be an
integer without nulls. Static feature columns must have finite,
non-null values and must not share names with temporal columns. Categorical
maps and real normalization are fitted using sequences represented in training
split 0, unless `normalize_on_all_data` is enabled. The processed feature
table has one row per sequence. Indexed datasets keep small scalar tables in
`dataset.json` and write larger or nested tables to Parquet.

### Image and video sources

Install `sequifier[images]` to use image sources. Temporal images live in one
flat folder per named view. Untimed images are named
`{sequence_id}-{frame_index}` plus an image extension; an untimed video view has
one `{sequence_id}` video per sequence. Decoded video frames are numbered from
zero in decode order. A separate `preconditioning_image`
source contains one `{sequence_id}` image per sequence in each folder. Its
`paths` maps view names to folders, even for a single view.

```yaml
image_sources:
  front:
    path: data/front_images
    type: images
    alignment:
      frames: 3
      items: 2
  side:
    path: data/side_videos
    type: videos
    alignment:
      frames: 1
      items: 2
preconditioning_image:
  paths:
    front: data/sequence_front_images
    side: data/sequence_side_images
```

`alignment` defaults to `{frames: 1, items: 1, phase: 0}`. `frames` and
`items` are positive integers; `phase` is an integer from zero through
`items - 1`. Every sequence starts at `itemPosition: 0`, and image frame indices
start at zero. With `p = frames`, `q = items`, and `h = phase`:

- For `p >= q`, item `i` receives frames from boundary `b(i)` through
  `b(i+1) - 1`, where `b(i) = ceil((i*p+h)/q) - ceil(h/q)`.
- For `p < q`, item `i` uses frame `floor((i*p+h)/q)`, repeating the latest
  image until the next frame becomes available.

For irregular item times, set `time_alignment_column` at the top level of the
preprocessing config. Timed media filenames use one of these patterns for every
sequence ID in a view:

- Videos: `{sequence_id}-{time}` (one video per sequence). The filename gives
  the first frame's time. Subsequent frame times come from video presentation
  timestamps, or the average frame rate if any timestamps are missing.
- Images with a known interval: frame zero is
  `{sequence_id}-0-{time}-{frame_interval_ms}`; later frames are
  `{sequence_id}-{frame_index}`. The positive interval is in milliseconds.
- Images with every frame timestamped:
  `{sequence_id}-{frame_index}-{time}` for all frames.

In filenames, `time` is either `HHmmssSSS` (relative time) or
`yyyyMMddHHmmssSSS` (absolute time). All rows in the time column must use the
same time representation as the media. Relative times use `HHmmssSSS` and
start at `000000000` for every sequence. Absolute times accept the 17-digit
filename format, `Datetime` values and ISO timestamps with 3 to 6 fractional
digits. A `Date` value or date-only ISO string represents midnight on that
date. Sequifier compares absolute values as written without timezone conversion.
Filename modes and time representations must be uniform across sequence IDs in
each view. Timed views require a positive per-view `max_frames_per_item` and do
not use `alignment` to determine frame counts.
If `max_frames_per_item` is set, it must be at least
`ceil(alignment.frames / alignment.items)`; untimed views otherwise lose frames.
Leave `alignment` at its default for timed views.

Sequifier orders frames and items in microseconds, rounding fractional video
frame times up to the next microsecond. At 30 fps the second frame becomes
available 33,334 microseconds after the first. An item at 33 milliseconds
still uses the first frame.

At each item, images since the previous item time (including images exactly at
the current item time) are pooled. If more than `max_frames_per_item` arrived,
the most recent images are kept. If none arrived, the latest prior image is
repeated. The first media frame must be available at or before the first item.
Timed views that reference external media share one item-time index. Keep it with
the processed data for training and inference.

```yaml
time_alignment_column: captureTime
image_sources:
  front:
    path: data/front_images
    type: images
    max_frames_per_item: 4
```

`time_alignment_column` is used for alignment and is excluded from model
features. It may be omitted from `selected_columns`.

Preprocessing checks all sequence IDs, contiguous image indices, exact frame
counts for untimed views, and decodability against the raw item grid. Untimed
views may have different frame counts when their configured rates cover the
same grid. Indexed datasets record media paths relative to their published directory.
Keep external media accessible at those paths. To publish a self-contained indexed
dataset, set `embed_media: true`. This stores aligned frames and masks with each
item and preconditioning images once per sequence in the static table.

Each source can set `resize_size` (default 256) and `crop_size` (default 224).
Sequifier resizes images by their shorter edge and then center crops them.
For reference-backed video, preprocessing writes one index per view beside
the processed data and records its path in metadata. The index contains each sequence's frame
timestamps, keyframe seek positions, and frame times for timed alignment.
Workers load an index when they first need its video and reject it if the media
signature or stream time base changed. Videos without reliable seeking use a
temporary indexed cache of transformed frames.

### 2\. Column Selection & Filtering

| Field | Type | Mandatory | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `time_alignment_column` | `str` | For timed media | `null` | Raw item-time column used to align timed images and video. Stored in a separate item-time index and excluded from model features. |
| `selected_columns` | `list[str]` | No | `null` | A specific list of columns to process. If `null`, all columns (except metadata) are processed. |
| `categorical_columns` | `list[str]` | No | `null` | Explicitly classify supported discrete processed columns as categorical instead of relying on dtype inference. Undeclared columns retain dtype-based inference. Columns cannot also appear in `real_columns`. When `column_data_types` is set, these columns must use an integer output dtype. |
| `real_columns` | `list[str]` | No | `null` | Explicitly classify processed numeric columns as real-valued. This is useful for integer-valued amounts, counts, and epoch timestamps that must retain ordinal meaning. Undeclared columns retain dtype-based inference. Columns cannot also appear in `categorical_columns`. When `column_data_types` is set, these columns must use a floating-point output dtype. |
| `cardinality_config` | `dict[str, object]` | No | `{}` | Per-categorical-column rules for retaining frequent values and optionally hashing the rest into buckets. See [Categorical cardinality and hashing](#4-categorical-cardinality-and-hashing). |
| `discretization_config` | `dict[str, object]` | No | `{}` | Convert numeric features into categorical bins using [fixed thresholds](#discretizing-numeric-features). |
| `column_data_types` | `dict[str, str]` | No | `null` | Optional output dtype map for processed columns, such as `Float32`, `Float64`, `Int32`, or `Int64`. For categorical features the integer width applies to the encoded IDs. A `Date` or `Datetime` dtype is accepted for a `time_alignment_column` or a `value_cutoff` column excluded from the output. Omit the dtype for a retained timestamp so preprocessing can infer it. Temporal and static feature overrides can be specified independently. Unspecified columns retain their inferred type. Names such as `float64` and `Float64` are equivalent. Parquet uses one unified sequence dtype. `pt` writes each variable to its configured tensor dtype. |
| `normalize_real_columns` | `bool` | No | Fitted setting or `true` | If `true`, Z-score normalizes real-valued columns. Set to `false` to preserve their original values. Statistics are still recorded in metadata. |
| `normalize_on_all_data` | `bool` | No | `false` | If `false`, numeric statistics and dynamic categorical vocabularies are fitted only on split 0; values seen only in later splits map to `[other]` or a configured hash bucket. Set to `true` to fit on all splits. |
| `max_rows` | `int` | No | `null` | Limits processing to the first N rows. Useful for rapid debugging. |
| `metadata_config_path` | `Optional[str]` | No | `null` | Use a preexisting metadata config for tokenizing discrete columns and, when enabled, standardizing real-valued columns. |
| `mask_column` | `Optional[str]` | No | `null` | A true value hides observations at that item during fitting, training and inference. Use a separate column for `split_column`. |
| `curriculum_column` | `Optional[str \| list[str]]` | No | `null` | One or more optional integer input columns to preserve as per-subsequence curriculum metadata. |
| `use_precomputed_maps`| `list[str]` | No | `null` | Load only the named temporal or static feature maps from `configs/id_maps/`. An omitted or empty list fits all vocabularies from the data. |

Column names cannot contain `module` or `_orig_mod`. Sequifier reserves these
fragments for model wrappers when saving and loading parameters.

Each `column_data_types` key must name a selected temporal or static feature,
the configured `time_alignment_column`, or the configured `split_column`.
When reusing a subset of fitted features, omit overrides for excluded features.

When fitting a new numeric category vocabulary, labels must be whole numbers.
For example, the labels `1000` and `2000` can use `Int8` storage when their
encoded IDs fit in that range. Supplying an integer dtype for fractional
measurements raises an error. Use `discretization_config` to define bins.
An existing fitted vocabulary with fractional labels keeps those labels.

For real features, Sequifier fits statistics and applies normalization in
`Float64` before casting the result to the configured output dtype. This
preserves small differences around a large mean, such as seconds between
timestamps stored as numeric features. Preparation rejects non-finite real
features after masking and conversion to the output dtype. If a value overflows
in `Float16`, choose a wider dtype such as `Float32`.

With `metadata_config_path`, omitting `normalize_real_columns` retains the fitted
setting. An explicit `true` or `false` overrides it while reusing the fitted
statistics. This applies to materialized windows, indexed datasets, depth
features and policy preparation. New fits default to `true`.

Training and inference require the same normalization setting across data
that shares a model interface. When normalization is enabled, the fitted
statistics must also agree. When it is disabled, preprocessing still records
the statistics so you can reuse them in a later preprocessing run.

With `metadata_config_path`, files and folders can use a subset of the fitted
features. Set `selected_columns` for temporal features and
`static_categorical_columns` or `static_real_columns` for static features.
Ordinary materialized windows allow changes in numeric width within the fitted
role. Switching a categorical feature to real or vice versa requires a new fit.
Indexed datasets and depth layouts retain the fitted dtypes.
Both storage formats reject new static features to preserve the fitted category
IDs. If the fitted metadata declares a `mask_column`, Sequifier uses it
automatically and rejects a conflicting name. To fit a new vocabulary, omit
`metadata_config_path`.

When reusing fitted metadata, Sequifier reads CSV categories using their
recorded label types. If a column was fitted as text, `001` and `1` remain
distinct labels even in a file containing only digits. Supply these labels as
text in Parquet too. Sequifier rejects a numeric column for a fitted text
vocabulary. An integer vocabulary accepts whole-number decimals such as
`1.0` and treats them as integers before lookup or hashing. These rules also
apply to static features. For policy data, the declared categorical action
labels also determine how Sequifier reads CSV columns named in `action_columns`.
Discretized columns still take numeric measurements as input.

When `curriculum_column` is set, each named column must be integer-valued and
constant within every generated subsequence. A list preserves several columns
so that a later training run can select any one of them. The values are stored
as metadata, not as model features. Different subsequences of one `sequenceId`
may use different values. For depth input, the values must also agree across
all repeated child rows for an outer item; depth PT output carries the same
per-window metadata. Names must be unique and non-empty, must exist in every
input file, and cannot be `sequenceId`, `itemPosition`, the mask column, or a
depth feature/position column. Names beginning with
`__sequifier_curriculum_value_` are reserved.

### 3\. Sequence Logic & Splitting

| Field | Type | Mandatory | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `splits.<name>.window_length` | `int` | **Yes** | - | Physical widths in split order, with one entry per split. Required for every split; widths from split 2 onward must equal the first width plus `prediction_alignment_steps - 1`. |
| `max_target_offset` | `int` | No | `1` | Number of future items retained after the model input window. Use `0` for BERT-style same-width inputs and targets; use `1` for causal next-item training. |
| `splits.<name>.fraction` | `float`| Conditional | `null` | Ordered split proportions for `within_sequence` and `between_sequence`. Must sum to 1.0 and must be omitted for `value_cutoff`. |
| `split_method` | `str` | No | `between_sequence` | How rows are assigned to splits: `within_sequence`, `between_sequence`, or `value_cutoff`. |
| `split_column` | `str` | Conditional | `null` | Required for `value_cutoff`. Names the integer, Date, or Datetime column compared with each split cutoff; it cannot be a mask, curriculum, sequence ID, or item-position column. |
| `splits.<name>.cutoff` | integer or timestamp | Conditional | `null` | Required for `value_cutoff`. Set increasing upper boundaries on every split except the last. Values must all be integers or all be ISO timestamp values. |
| `window_stride` | `int` | No | First split width | Stored-window stride for distributed splits. |
| `splits.<name>.prediction_aligned` | `bool` | No | `false` | Anchor prediction groups to this split’s end. All other splits use distributed placement. |
| `prediction_alignment_steps` | `int` | No | `1` | Number of consecutive prediction groups represented by each aligned stored window. |
| `prediction_length` | `int` | Conditional | `null` | Required for prediction-aligned splits; number of output positions per window. |
| `target_offset` | `int` | Conditional | `null` | Required for prediction-aligned splits; must equal `max_target_offset`. |

All windows store their absolute start position and split target bounds,
including distributed windows and depth-layout PT windows.

`within_sequence` multiplies each cumulative decimal fraction by the sequence
length and rounds down to the nearest whole item. The last split gets the
remaining items. For example, fractions `0.7`, `0.1`, and `0.2` divide a
ten-item sequence into seven, one, and two items.

`value_cutoff` applies the same boundaries to every sequence. Values equal to a
boundary belong to the later split, and the split column must be non-decreasing
within each sequence. Integer columns require integer boundaries. Timestamp
columns support Polars `Date` and `Datetime` values, or ISO timestamp strings
that can be parsed as UTC; `Time` and `Duration` are not supported. A timestamp
split column may be retained in preprocessing output by including it in
`selected_columns` (or by leaving `selected_columns: null`), but timestamp
columns cannot be model inputs or targets in training or inference. Any other
typed temporal column is rejected. The name `__sequifier_split_value` is
reserved for preprocessing internals.

To align validation or test predictions exactly to their split positions, configure
the named splits and the model's prediction view:

```yaml
max_target_offset: 1
window_stride: 128
prediction_length: 2
target_offset: 1
splits:
  train:
    window_length: 129
    fraction: 0.8
  validation:
    window_length: 129
    prediction_aligned: true
    fraction: 0.1
  test:
    window_length: 129
    prediction_aligned: true
    fraction: 0.1
```

Aligned splits place the last prediction group at the split end and step backward
by `prediction_length`. The first group may begin before the split; its earlier
predictions are masked from loss, metrics, and inference output. Inputs may use
preceding rows from the same sequence. Missing history at the sequence start is
left-padded. The stored windows never read beyond the split end. An aligned
split requires `target_offset == max_target_offset`. Training and inference must
use matching `target_offset` and `prediction_length`. Training can sample additional model
views with `phases.<name>.learning.window_stride`; aligned inference requires
`input.window_stride: null`. Empty splits produce no windows.

Prediction-aligned inference supports generative and embedding output without
autoregressive generation. Aligned embeddings are labeled with the target row
predicted from each activation and use the target validity mask. For a causal
model with `target_offset: 1`, the embedding labeled as row N represents the
context before row N; it does not include row N's value. Embeddings from other
splits retain their input-position labels.

Distributed splits spread windows evenly using the preprocessing `window_stride`.
They normally keep each split's history separate. For recorded sequences and
tables that retain a fitted arrival action, a window can include preceding rows
from the same sequence. This lets the first action in the split use the
observation immediately before it. Only targets inside the split contribute to
the loss. The same placement rules apply to depth-layout PT output.

### 4\. Performance & System

| Field | Type | Mandatory | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `run.reproducibility.seed` | `int` or `random` | No | `1010` | With `random`, preprocessing records the chosen integer in the run receipt. Reusing an existing dataset preserves its seed and splits. |
| `run.execution.data_loading.num_workers` | `int` | No | Max Cores | Maximum worker processes for eligible preprocessing stages. Use `1` for serial window preparation. A value of `0` falls back to the CPU count for that operation. Depth preprocessing supports multi-file CSV and Parquet inputs and uncapped single Parquet files with multiple row groups. |
| `batches_per_file` | `int` | No | `1024` | Buffer flush threshold per split. For flat input, counts sequence-window groups in PT and Parquet output (including merged output); a byte limit can flush earlier. For depth input, counts windows in PT output. |
| `process_by_file` | `bool` | No | `true` | Memory optimization. If `true`, processes one input file at a time. |

When building materialized windows, Sequifier keeps each sequence in one
worker batch. A file with fewer sequences than workers uses fewer batches.

-----

Masked items keep their position in the sequence. Their measurements do not
contribute to feature statistics, vocabularies, losses or evaluation metrics.
Hidden categorical inputs use the mask token. Real inputs use zero in model
units. Temporal images and depth slots are unavailable. Recorded incoming
actions, their presence indicators and per-sequence labels remain available.
BERT draws corruption spans only where a target is available.

When reusing fitted action or feedback columns, `incomingActionPresent` takes
precedence over placeholder values in the raw table. At a reset (`0` or `false`),
Sequifier applies the fitted feature transform to the configured
`feedback.<column>.initial` value. Without an initial value, real inputs
receive zero in model units and categorical inputs receive the mask token.
For supervised datasets, a reset is allowed only at `itemPosition: 0`.
Every later position requires a complete incoming action. A continuation
can supply an action at position zero as feedback, but that position never
contributes an action target.

These rules apply to materialized windows and indexed data, even when
`selected_columns` keeps only a dedicated feedback column and omits the
recorded action and the flag. For repeated depth rows, use the same flag
on every row of an item.

All storage formats preserve the mask. Materialized CSV and Parquet windows
store it as an `__observation_mask` row, and PT windows store a boolean tensor.
For image-only inputs with static targets, the temporal table can contain just
`sequenceId` and `itemPosition`. Without a `mask_column`, materialized windows
store an all-false mask to preserve their coordinates and width.

Materialized windows contain model inputs for supervised training, evaluation and
prediction. To share a prepared dataset with policy workflows or environment
rollouts, set `storage: indexed` and `output_path`. The indexed store writes each selected temporal feature in model space
and each static feature once per sequence. Each split records its item ranges.
Readers derive window coordinates from those ranges and the window placement
settings. They use the fitted metadata to recover input units at the precision of the stored
dtype. Categorical IDs recover their fitted label and type, or the reserved token or
hash bucket they represent. The observation mask marks discarded measurements, and
depth masks identify occupied slots. Incoming actions retain their presence on masked
rows. When reusing fitted action columns from CSV or Parquet, the indexed
store also saves real commands before normalization or conversion to the
feature dtype. Policy replay reads those commands in their original units.
Declared passthrough fields keep their input values.

## Key Trade-offs and Decisions

### 1\. `write_format`: `parquet` vs. `pt`

  * **Choose `parquet` (default):** Unless you have a specific reason, use `parquet`. *Note: If you are doing distributed training, Parquet support is currently in **Beta**.*
  * **Choose `pt`:** Use `pt` data loading if speed and CPU overhead are your primary bottlenecks, **or if you are running multi-GPU distributed training.** This format is the most stable choice for high-throughput scaling.

### 2\. Stored windows and model windows

Preprocessing stores windows of the configured width for each split. Distributed
splits use `window_stride`; aligned stored windows step by
`prediction_alignment_steps × prediction_length`. Training's `context_length`
is the model input width. Each selected split width must be at least
`context_length + max_target_offset`. Training's
`window_stride` is separate: `null` uses one right-aligned model view per stored
window, while a positive integer samples additional views *within* a longer
stored window. If the two widths are equal, `window_stride` adds no views.

Aligned inference reads `prediction_alignment_steps` model views from each
stored window, moving right by `prediction_length` positions for each view.
Preprocessing requires room for all prediction groups after `max_target_offset`;
training and inference also check the width against the model's `context_length`.
To use the entire window, choose its width as
`context_length + target_offset + (prediction_alignment_steps - 1) × prediction_length`.
Earlier positions outside the split are masked from prediction output.
Declare `splits` in order, starting with `train` for fitting. Set a `window_length` for each split. The first two
split widths can differ; every later split width must equal the first width
plus `prediction_alignment_steps - 1`, even when that split uses distributed
placement.

For example, with `context_length: 128`, `target_offset: 1`, and three splits,
the following gives aligned splits room for three two-position prediction
groups:

```yaml
max_target_offset: 1
prediction_length: 2
prediction_alignment_steps: 3
target_offset: 1
splits:
  train:
    window_length: 131
    fraction: 0.8
  validation:
    window_length: 133
    prediction_aligned: true
    fraction: 0.1
  test:
    window_length: 133
    prediction_aligned: true
    fraction: 0.1
```

| Scenario | Suggested settings | Trade-off |
| --- | --- | --- |
| Many short or varied-length sequences | Store the minimum width (for example, `window_length: 129` on each split for `context_length: 128`, `max_target_offset: 1`), use a preprocessing `window_stride` near 128, and set training `window_stride: null`. | Limits padding and stores roughly one copy of long sequences, but targets near window boundaries have less preceding context. |
| More overlap during training | Keep that width; reduce the preprocessing `window_stride` to a fraction of the training `context_length`. | Roughly 2× or 4× as many stored events for long sequences. |
| Long sequences, several model views per stored window | Use a longer stored width (for example, `window_length: 513` on each split, `window_stride: 384`, `context_length: 128`, training config `window_stride: 128`). | About 1.3× stored events on long sequences; short sequences pad to 513, and more model views cost more compute. |
| Dense evaluation with nearly full preceding context at each window's right edge | Use `prediction_aligned: true` on the selected splits for exact split coverage, or a small preprocessing `window_stride` for distributed evaluation. | More stored windows and more evaluation compute. |

Self-attention lets the model use relationships between positions within a
window, so heavily overlapping stored windows are often unnecessary. Small
preprocessing strides increase storage and compute and may put very similar
windows in a training batch. Sequifier currently computes training loss over
all valid decoded positions of each model view, regardless of
`prediction_length`. With causal next-event targets, each decoded position
predicts its own next event. A smaller stride gives more targets a view with
substantial preceding context, even though adjacent inputs overlap.
`prediction_length` selects the final consecutive output positions during
inference; it does not make one position predict several future events. Short
sequences are left-padded to their split's stored width regardless of stride;
inspect the sequence-length distribution before choosing a long stored width.

### 3\. Distributed and prediction-aligned placement

Distributed placement adjusts starts to cover each split evenly and includes
the final available window. Prediction-aligned placement anchors stored windows
to the split end, then steps backward by
`prediction_alignment_steps × prediction_length`. Each stored window contains
`prediction_alignment_steps` consecutive prediction groups. When the split
length is not divisible by this spacing, the first window includes positions
before the split; those predictions are masked.

### Discretizing numeric features

Use `discretization_config` to replace a numeric measurement with a categorical
feature of the same name. For example, the following transaction data uses
dollars for `amount` and seconds for `elapsed`.

```yaml
categorical_columns: [amount, elapsed]
discretization_config:
  amount: {thresholds: [10, 50, 100, 500, 1000, 5000]}
  elapsed: {thresholds: [0.5, 1, 60, 3600]}
```

Each threshold starts a new bin. An amount below 10 maps to `[bin:0]`,
10 through values below 50 map to `[bin:1]`, and 5000 or more maps to
`[bin:6]`. Every bin gets its own ID even if it is empty in training.
Decoding returns a bin label. To retain the original value as a separate
feature, copy it to a second source column before preprocessing.

- Provide a nonempty, strictly increasing list of finite numbers in the
  source units. Comparisons use the original integer or floating-point
  values before any output cast. Neither normalization setting affects bins.
- List each discretized temporal or depth feature in `categorical_columns`
  and each discretized static feature in `static_categorical_columns`.
  Depth features use the same rule for each occupied slot.
- Remove the feature from `real_columns` or `static_real_columns`. It cannot
  also use `cardinality_config` or `use_precomputed_maps`. The output dtype
  defaults to `Int64`. Any override must be an integer type large enough
  for all bins and the reserved IDs.

Preprocessing saves the thresholds in dataset metadata. When reusing
`metadata_config_path`, omit the rules or supply the same partition.
Exported models reuse the saved thresholds for fresh raw inputs. For a
prediction target, use a categorical loss such as `CrossEntropyLoss`.
To represent each transaction field as a separate token, see
[horizontal feature groups](train.md#horizontal-feature-groups).

### 4. Categorical cardinality and hashing

Use `cardinality_config` to limit the number of distinct IDs created for a
categorical column. Each key is a column name. For example, keep the 10,000 most
frequent product IDs and hash every other product ID into 4,096 buckets:

```yaml
categorical_columns:
- product_id
cardinality_config:
  product_id:
    max_categories: 10000
    hashing:
      num_buckets: 4096
      seed: 42
```

`max_categories` retains at most that many values, ranked by frequency. Alternatively,
`min_count` retains every value occurring at least that many times. Both must be
positive integers and cannot be used together. Retained values keep individual
IDs; all remaining non-null values, including values first seen in later
splits, map to a hash bucket when `hashing` is configured. Without `hashing`,
non-retained values map to `[other]` instead. To hash all ordinary categorical
values, omit both retention settings:

```yaml
cardinality_config:
  product_id:
    hashing:
      num_buckets: 4096
```

`num_buckets` is a positive integer. The optional `hashing.seed` defaults to
`0` and is separate from the preprocessing `run.reproducibility.seed`. Hashing is stable
for strings, booleans, and integers. Multiple values can land in the same
bucket, so their original identities cannot be recovered from preprocessed
data. Decoded bucket values appear as `[hash_bucket:k]`. Preprocessing rejects
nulls in visible observations. Hidden categorical observations receive
`[mask]` and do not contribute to the frequency counts.

By default, frequencies and retained values are fitted on split 0. Set
`normalize_on_all_data: true` to fit them on all data. For temporal features,
include the column in `selected_columns` and `categorical_columns` when those
lists are set. Declare static features in `static_categorical_columns` and use
the same `cardinality_config` mapping. Static fitting counts each training
sequence once. Reusing metadata preserves the fitted vocabulary and hash rules.
A configured column cannot also appear in `use_precomputed_maps`. Preprocessing hashing is independent of
the model interface's `categorical_hashing` setting described in the
[training guide](train.md#categorical-multi-hash-embeddings-and-targets).

### 5. Advanced: Static Vocabularies (Custom ID Maps)

By default, Sequifier dynamically builds ID maps from the data found in the input file. However, in production systems, you often need a **fixed vocabulary** to ensure that ID "105" always maps to "Item_X", regardless of the daily training batch.

To use a static vocabulary:
1. Create a folder `configs/id_maps/` in your project root.
2. Add JSON files named `{COLUMN_NAME}.json` and list the desired columns in `use_precomputed_maps`.
3. Give each ordinary data value a distinct integer ID. The smallest ordinary ID must be **3**. Reserved labels may be included only with their fixed IDs.

Write IDs as JSON numbers with integral values. Both `3` and `3.0` are valid.
Sequifier rejects fractional values, strings, booleans and `null`.
Keys must also be distinct in the column's fitted label type. For example,
`{"01": 3, "1": 4}` is valid for a text column. An integer column would give
both keys the label `1`, so preprocessing rejects that map in either order.
Event triggers, categorical actions, and decoded forecasts use the same fitted
label type. Decoding also checks reserved IDs. For example, `{"red": 1}`
is invalid because ID `1` belongs to `[other]`.
IDs may have gaps. The decoder can predict those IDs. A decoded forecast
reports them as `other`, separate from the reserved token `[other]`.

> **Reserved Indices:**
> * **0**: Reserved for `[unknown]` (padding/missing).
> * **1**: Reserved for `[other]` (unseen values not in your map).
> * **2**: Reserved for `[mask]`.
> * **3+**: Your data.

**Example `configs/id_maps/itemId.json`:**
```json
{
    "apple": 3,
    "banana": 4,
    "cherry": 5
}
```
-----

## Outputs

With `storage: windows`, preprocessing generates the following files. An explicit `output_path` replaces the default dataset directory for both data and metadata.

1.  **Data Files:** Located in `data/[NAME]/` by default, or in the configured `output_path`. Depending on your configuration, these will be merged files such as `[NAME]-split0.parquet` (Training), `[NAME]-split1.parquet` (Validation), etc., or split folders such as `[NAME]-split0/` containing `.pt` or `.parquet` shards.
2.  **Metadata Config:** Located in `data/[NAME]/metadata.json`. Each unmerged split folder includes its own shard inventory and fitted transforms so inference can validate it independently of the parent directory.
      * **Crucial:** This file contains the integer mappings for categorical variables (`id_maps`), statistics for real variables (`selected_columns_statistics`), and whether those variables were normalized (`normalize_real_columns`).
      * **Next Step:** Reference this file from `datasets.<dataset>.sources.<name>.metadata_config_path` in a training config. Training embeds the fitted preprocessing metadata and available split paths in each exported model.

## Named depth layouts

Repeated rows can describe one outer item with a fixed-capacity child collection.
Depth behavior is explicit; a column named `subItemPosition` alone remains an
ordinary flat feature.

```yaml
preprocessing_data_path: data/raw-items
read_format: parquet
write_format: pt
merge_output: false
selected_columns:
- accountType
- subitemType
- subitemAmount
- nextAction
depth_layouts:
  subitems:
    position_column: subItemPosition
    columns:
    - subitemType
    - subitemAmount
    position_base: 0
    allow_gaps: false
    max_depth_length: 16
max_target_offset: 1
window_stride: 128
run:
  project_root: .
splits:
  train:
    window_length: 129
    fraction: 0.8
  validation:
    window_length: 129
    fraction: 0.1
  test:
    window_length: 129
    fraction: 0.1
```

Every file must contain the depth position column, which is read automatically
and excluded from feature statistics and output types. Configured
`curriculum_column` values are also read automatically and cannot be used as
the depth position or a depth feature. Configure at most one raw layout and use PT
without merging for materialized windows. When using `mask_column`, all child
rows of an item must agree on its value. Reused metadata must have the same
complete layout definition, output types, and normalization policy. Sequence
identifiers and item positions must have integer source types and fit signed
Int64; curriculum and depth positions must have integer source types.

Within each source file, rows for one `(sequenceId, itemPosition)` must be
adjacent, and distinct item coordinates must increase in that order. An item
may occur in only one file. Files may cover interleaved coordinate ranges;
the adapter merges their ordered item streams without a temporary database.
For large file counts, the merge uses bounded fan-in and temporary sorted runs.
`max_rows` counts complete outer items in global coordinate order. Ordering
and cross-file uniqueness are checked across the full input, including items
beyond `max_rows`. Shallow features must agree across every child row before
casting or mapping. Shallow statistics count each item once; deep
statistics count occupied child slots. Both populations are selected before
split extraction. Materialization encodes each item once and uses bounded
windows and output batches; `batches_per_file` bounds the number of windows
accumulated per split. For a single Parquet file with multiple row groups and
no `max_rows`, this adapter uses `run.execution.data_loading.num_workers` to parallelize auditing, metadata
fitting, and window materialization. For multi-file inputs, workers fit the selected
items by file and materialize PT windows by sequence. Temporary runs index the
items by sequence so a worker can read just the relevant byte ranges from each
source. The global coordinate audit still checks items beyond `max_rows`.

Child positions map to physical slots by subtracting `position_base`. Without
`allow_gaps`, occupied slots must be a prefix starting at zero. Tail padding is
always allowed. With gaps enabled, physical slots remain unchanged. Outer item
positions must be continuous within each selected sequence. An item in this raw
format must have at least one child; null child rows do not encode emptiness.

Sequifier writes and validates the PT tensor-batch envelope. The payload
stores shallow tensors as `[N,W]`, deep tensors as `[N,W,D]`, boolean masks under
`metadata.depth_valid_masks.<layout>`, and the absolute window and split-boundary
positions needed to enforce split ownership. Optional signed Int64 curriculum
values are stored under `metadata.sample_positions`; their source names are
stored under `metadata.curriculum_columns`, and multiple preserved columns use
shape `[N,C]`. Generated metadata records whether the dataset is tabular
or includes depth. A model interface retains the dataset kind even when it selects
only shallow columns from a depth dataset.
Categorical padding is the existing unknown-token ID (zero); real padding is
finite zero after normalization. Temporal padding has false depth masks.

External tensor payloads may contain several layouts with different capacities
and independently empty collections. Use `StoredTensorBatch`, `save_pt_payload`,
and `load_pt_payload` in `sequifier.io.pt_payload`, supplying the complete layout
registry and categorical vocabulary sizes. All stored feature values, including
masked slots, must have legal categorical indices and finite real values. Empty
collections use an all-false mask. Missing masks and forbidden internal gaps are
errors. Selected interfaces compare only relevant layout feature membership and
layout properties, so unused stored layouts/features can be added independently.

To consume a named layout during training, configure a `depth_transformer`
ingestion branch whose `layout` names this entry and whose `columns` are selected
features from it. See [the training guide](train.md#depth-encoders-and-nested-composites).

## Import sequence demonstrations

`operation: import_sequences` selects the explicit policy-data import operation.
It accepts a `source`, a model-independent `policy_binding` and an `output_path`
for the dataset directory. The directory contains a `manifest.json` and ordered
Parquet shards named `part-00000.parquet`, `part-00001.parquet` and so on.
`episodes_per_shard` sets the maximum number of complete episodes per shard. By default all episodes stream into one file.
Scalar static records live in the manifest when their combined JSON fits
within 4,096 characters. Larger or nested static inputs use `sequence-metadata.parquet` with one row per episode. Sources can be raw CSV/Parquet item tables,
indexed split references, or published sequence datasets selected with
`source.manifest_path`. Import preserves domain values and missing transition
information. When importing a split that starts mid-episode, Sequifier numbers
the rows from `itemPosition: 0` and retains the original episode offset.
Return-conditioned policies use this offset to locate the finite horizon for
returns and IQL bootstrapping. Policy training can also use raw tables directly.

Importing an encoded source requires a recoverable raw label for every
visible categorical observation and static input. Reserved tokens such as
`[other]`, hash buckets and discretization bins cannot identify the original
value. Import stops at the affected column, sequence and item position. Use
the original raw table for the import, or use the prepared split directly
for model inputs. Masked observations and empty depth slots need no label.
Categorical actions must match the policy vocabulary after decoding. A policy
that expects integer `1` rejects a text action such as `"01"`.

For table sources, set `passthrough_columns: [tick]` on `import_sequences` to
retain an auxiliary column in the published decision table. A later preprocessing
step can then use `split_column: tick` without treating it as a model feature.

Both `import_sequences` and `prepare_policy` accept `initialize_from` to resolve
the authored `policy_binding` against a model artifact. When the artifact has
multiple interfaces, set `model_interface` to the actor's interface name. A
single-interface artifact selects its sole interface automatically.

```yaml
initialize_from: models/mixed.pt
model_interface: actor
```

The operation publishes a manifest and a decisions table. Datasets with static inputs also have a per-sequence metadata table.
See [policy learning](../policy-learning.md#offline-data) and
[import-policy-sequences.yaml](../example_inputs/configs/import-policy-sequences.yaml).

## Indexed sequence output

Set `storage: indexed` and `output_path` in a supervised preprocessing config to write a shared
sequence store. Use the usual input, split, and window placement settings. The
store writes each item once in shared Parquet shards. Its single `dataset.json`
contains the fitted feature metadata, the physical spans of each sequence, and
the ranges belonging to each named split. Use a selector such as
`dataset.json#train` to read one split. Use `dataset.json` as the fitted
metadata for explicit preparation of new data.
For a store shared with policy phases, use `indexed_passthrough` to keep auxiliary
columns such as `reward`, `terminated`, and `truncated` in
their original representation. Training and evaluation phases can reference
the recorded split views directly. Both pathways retain the integer `sequenceId` for joins.
Use a distinct signed 64-bit integer for each sequence across sources you combine.
Rows for the same sequence share its ID. IDs may have gaps and arrive in any order.
For `between_sequence` splits, Sequifier uses sequence IDs and any declared
`groupId` values. Identical feature values across distinct sequences do not
affect placement. Assign a shared `groupId` to keep related sequences together.
For depth data, the limit counts whole items and includes all their child rows.
An optional `sequenceName` labels that sequence across its rows. Its default is the
string representation of `sequenceId`. A DPO span's episode label must identify
one eligible episode in its named source.

```yaml
preprocessing_data_path: data/events.csv
storage: indexed
output_path: data/events-indexed
split_method: between_sequence
splits:
  train:
    window_length: 129
    fraction: 0.8
  validation:
    window_length: 129
    fraction: 0.2
```

## Policy preprocessing output

Use `operation: prepare_policy` for policy demonstrations. It takes the same
`source` and `policy_binding` declarations as `import_sequences`, and adds
named splits, per-split window lengths, `window_stride`, prediction alignment, and optional overrides
for categorical and real feature roles. Set `output_path` to the destination directory.

Policy and supervised indexed preparation write shared Parquet item shards. Each
episode is stored once. The dataset manifest holds sequence identities, named
split ranges and fitted feature metadata. Select a split through the dataset
and split name, or use a selector such as `dataset.json#train`. Reading a
temporal split can use earlier observations for context while targets stay
within its range. When you prepare that split again, the observation preceding
its first target still supplies context. Its incoming action stays outside the
new target range. For held-out evaluation in either supervised or policy training,
use an indexed split that did not contribute to fitting. Setting
`normalize_on_all_data: true` includes every split in the fit, so those splits
cannot serve as held-out evaluation data.

When fitting policy features from seeded episodes, Sequifier includes the
visible seed history that fits alongside the first observation. These rows
contribute to vocabularies and normalization statistics without adding training
targets. Masked observations remain excluded. A new categorical mapping for
`incomingActionPresent` always includes both reset (`0`) and continuation
(`1`), even if the demonstrations contain only one of them.

Use `selected_columns` to choose temporal features, `static_data_path` and
the static column roles for per-sequence features, and `curriculum_column` to
retain curriculum positions on supervised windows read from the same store.
When inferring observations from `selected_columns`, Sequifier excludes the
physical action columns, feedback fields and `incomingActionPresent`. For
example, with `source.action_columns: {speed: speed_command}`, `speed` can
be a measured observation while `speed_command` holds the recorded action.

`column_data_types` accepts `Float16`, `Float32`, and `Float64` for real policy features and integer dtypes for categorical IDs. Real features retain their input precision by default. Integer-valued features declared real use `Float64`. A supplied dtype must agree with the
original dtype when reusing frozen preprocessing metadata. With `initialize_from`,
action columns, feedback columns and `incomingActionPresent` inherit their
fitted dtypes from the model. Conflicting overrides raise an error.
`depth_layouts` accepts the same repeated child rows as supervised preprocessing.
Policy sequence tables may also provide one list and depth mask per item.
Image configuration uses `image_sources`, `preconditioning_image`, and
`time_alignment_column`. Policy preparation preserves external media references by default.
Set `embed_media: true` to embed all views, including prefix images. Media
recorded inline by a simulator stays inline.
For `prepare_policy` and `import_sequences`, declare the raw observation mask
only in `source.mask_column`. A frozen mask name is inherited and a conflicting
name raises an error. Either the source mask or a sequence manifest’s mask can
hide a row. Masked observations are excluded from feature fitting. Set `indexed_passthrough` to retain auxiliary
columns such as a timestamp. These columns keep their recorded types. Sequence
manifests carry rewards and boundary flags through preparation automatically.
Include `__collection` in `indexed_passthrough` to keep recorded scores.
Policy preparation uses `run.execution.data_loading.num_workers` for episode-level
parallelism. Set it to 1 to run inline. An omitted or zero value uses the CPU
count, capped by the number of episodes in each pass. Within-sequence fitting
and fitting on all data combine auditing and fitting in one pass, followed by
encoding. Training-only between-sequence and cutoff splits audit first, fit the
training intervals next, and encode last. Fully frozen feature metadata skips
fitting. Changing the worker count preserves split membership.

For a single input, `preprocessing_data_path` can supply the location in YAML
or Python while `source.columns` supplies feature roles when needed.
The CLI's `--preprocessing-data-path` replaces the source location. In a training
plan, the producing phase supplies its committed manifest to the same preparation.
Use `cardinality_config` to fit bounded observation or static-feature vocabularies,
for example `{place: {max_categories: 100, hashing: {num_buckets: 16, seed: 7}}}`.
Policy preparation uses the same count thresholds, ranking and hashing as supervised
preprocessing. A supplied rule must agree with reused preprocessing metadata.
The policy binding defines the action and feedback vocabularies. When reusing
a frozen categorical vocabulary for a recorded action or its feedback, each
declared action label needs a distinct, non-reserved ID in that vocabulary.
This includes labels absent from the episodes being prepared.
List `train` first in both modes. It owns fitting by default. Set `normalize_on_all_data: true` to fit on all splits.
Omitting `window_stride` or setting it to `null` uses the training split’s window length
for every split. Policy preparation uses the same between-sequence assignment as supervised preprocessing and direct
policy training. Assignment uses sequence IDs and any declared `groupId` values.
Identical observations or media do not link different sequences. Give copies
of the same demonstration a common `groupId` to keep them in one split.
Use `within_sequence` for fractional temporal
ranges or `value_cutoff` with a monotonic source column as `split_column`.
For example, set `split_column: tick` and declare only `obs` as a policy
observation to split by time while fitting only `obs`.
Both preprocessors require an estimated training-window share of at least 50%.
Set `ALLOW_LARGE_SPLITS=1` to allow a smaller share with a warning.
Declared categorical and real roles must agree with the frozen metadata in both modes.
Offline policy training requires independent training and evaluation episodes. Temporal
ranges are also available for inference or for training with independently sourced evaluation data.
When a split starts mid-episode, earlier observations and their incoming actions can fill
the model context. Each target belongs to the split containing its arrival row.
Rewards, action records, and transition flags retain their domain values.
When a target and its own action feedback share a name, the feature column holds
the action that produced each observation. The reset row uses the configured initial feedback.
Set `metadata_config_path` to reuse an established feature contract. Structured
depth demonstrations use that frozen metadata and supply the corresponding
per-item depth masks.
Image demonstrations can reuse frozen image metadata by supplying the matching
frames and masks as observations. The indexed store keeps those aligned frames
with the item data and keeps preconditioning images with the static data.

Preprocessing builds the complete dataset in a temporary directory, then publishes
its split, metadata and media files together. Replacing a dataset retires its previous
members. An interrupted attempt leaves the previous publication available. Retry
the same command to rebuild the dataset.

The project catalog records the inputs, settings and resolved seed of a completed
publication. Repeating the same request reuses the published dataset. Use
`--strict` to detect source metadata changes at existing paths. Policy training
computes episode eligibility for its selected policy when it first opens the corpus.

To prepare fresh inputs, give `prepare_inference` one source of fitted transforms
and a new output directory. With a trained model you can build the dataset directly.

```yaml
operation: prepare_inference
preprocessing_data_path: data/fresh-control-decisions.csv
read_format: csv
model_path: models/policy.pt
model_interface: actor
action_columns: {move: incoming_action}
output_path: data/prediction
```

Use `action_columns` to map logical actions to recorded columns. Preparation
preserves the mapped columns and saves the mapping for indexed prediction.
For CSV, declaring the mapping here lets Sequifier read a text action like
`001` using its original label type. A later mapping cannot restore lost zeros.
When an incoming real action also serves as a forecast feature, preparation
stores its executed value separately. For example, `action_columns: {steer: steer}`
applies the fitted transform to the `steer` feature and keeps the original
command for policy feedback. The same applies to a mapping such as
`{steer: previous_steer}` when `previous_steer` is a fitted real feature.
Listing the column in `passthrough_columns` explicitly keeps only its raw
value. A sequence manifest supplies its own action column mapping.

Select `model_interface` for a multi-interface policy model. If the training
dataset metadata is already available, you can use that JSON as the source.

```yaml
operation: prepare_inference
preprocessing_data_path: data/new-events.parquet
metadata_config_path: data/events-indexed/dataset.json
output_path: data/new-events-indexed
```

With `model_path`, supply `static_data_path` when the model uses static
conditioning inputs. You can omit static prediction labels, including the
entire table if it only contains labels. With `metadata_config_path` alone,
preparation keeps the fitted static fields you supply. Inference checks for
required inputs when you select a model.

Supply media locations for external images. A structured rollout can supply a
preconditioning image in its recorded static table.
Use `passthrough_columns` for auxiliary policy inputs such as a desired-return
column that is absent from the training feature metadata.
You can point `preprocessing_data_path` at a rollout manifest and reuse the same
frozen metadata. Use `read_format: sequence` for a manifest without a `.json`
suffix. Preparation includes all observation rows, including the final successor.

Direct raw inference also reads fitted transforms from the model. To save a
policy’s metadata as a separate JSON file, use `operation: export_metadata`
with `model_path`, optional `model_interface`, and `output_path`.

## Rollout inputs

Set `preprocessing_data_path` to the rollout manifest. Each row contains the observation and its incoming action. For `operation: prepare_policy`, use `source.manifest_path`. [Rollout configuration and examples](../rollout.md#reusing-rollout-data)

Keep prediction coordinates and generated columns such as `action_log_probability`
out of feature and action declarations. Dedicated mask, policy feedback, and
passthrough options can refer to the recorded fields they consume.
