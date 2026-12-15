# Proposal for discretizing continuous features

Add one optional mapping beside `cardinality_config` in preprocessing. Each
entry converts a numeric feature into a categorical feature of the same name.
Start with explicit thresholds. They cover the reference model’s default
amount bins, require no extra pass over the data, and give every dataset
the same vocabulary even when rare values are absent from training.

```yaml
categorical_columns: [amount]
discretization_config:
  amount: {thresholds: [10, 50, 100, 500, 1000, 5000]}
```

This reproduces the default amount partition in
[NVIDIA’s transaction tokenizer](https://github.com/NVIDIA-AI-Blueprints/transaction-foundation-model/blob/main/src/tokenizer/financial_pipeline.py#L201-L210).
Supply numeric amounts in dollars, with currency strings already parsed.
For integer cents, multiply the thresholds by 100. To use the exact amount
as a regression target alongside a binned input, supply a second source
column and discretize only the input.

The two settings answer different questions. `discretization_config` decides
which measurements share an interval. `cardinality_config` decides which
distinct labels keep their own IDs. Keeping them separate lets a transaction
recipe bin amounts and hash merchants independently.

## What the model sees

The bin index is the number of thresholds less than or equal to the value.
Each threshold starts a new bin. The first and last bins extend indefinitely.

| Input amount | Decoded category | Stored ID |
| --- | --- | --- |
| −5 or 9.99 | `[bin:0]` | 3 |
| 10 or 42.75 | `[bin:1]` | 4 |
| 50 | `[bin:2]` | 5 |
| 5000 or 12000 | `[bin:6]` | 9 |

Reserve every bin in numeric order starting at `SPECIAL_TOKEN_IDS.user_start`.
The example has seven categories, ten embedding rows including the three
reserved IDs, and seven prediction classes by default. Even if every training
amount is under 5000, an amount of 5000 at inference still gets ID 9.

Use the existing [horizontal ingestion](../configs/train.md#horizontal-feature-groups)
to put fields in causal order. For a reduced transaction with three fields,
the following fragment belongs under `model.interfaces.transactions`.

```yaml
input_columns: [amount, merchant, mcc]
target_columns: [amount, merchant, mcc]
ingestion:
  type: horizontal
  groups: [[amount], [merchant], [mcc]]
decoder: {type: linear, prediction_length: 1}
```

With categorical merchant and MCC inputs, use `CrossEntropyLoss` for all
three targets. The previous transaction predicts the next amount bin, which
then conditions the merchant prediction. Each transaction remains one
`itemPosition`. This reproduces the amount bins and illustrates field order.
Sequifier retains its per-feature vocabularies and prediction heads, so the
example does not imply compatibility with NVIDIA’s tokenizer IDs or checkpoint.

## Configuration rules

- Default to `{}`. A rule requires one nonempty list of finite, strictly
  increasing numbers in source units. Reject booleans, duplicates, unknown
  keys and unsorted thresholds. Report the column and offending entry.
- Apply rules to selected integer or floating-point features in supervised
  preprocessing, including static features and occupied depth elements.
  Keep the existing selection rules. Exclude coordinates, control columns,
  passthrough fields and recorded actions.
- Require each discretized feature in `categorical_columns` or, for static
  features, `static_categorical_columns`. Remove the feature from
  `real_columns` or `static_real_columns`.
  Reject conflicts with those lists, `cardinality_config` or
  `use_precomputed_maps` for the same feature. Each bin already has a fixed ID.
- Compare values before normalization or any output cast. Default to
  `Int64` and allow only integer `column_data_types` that fit every ID.
  Preserve existing null, non-finite, mask and padding rules. Neither
  normalization flag changes a fixed partition.

## Implementation

1. **Validate once.** Add a strict per-column rule to
   [PreprocessorModel](../../src/sequifier/config/preprocess_config.py).
   Follow the existing column checks and treat the mapping as opaque to
   [path resolution](../../src/sequifier/planning/settings.py). A threshold
   edit must invalidate a prepared dataset even if the bin count is unchanged.
2. **Build the vocabulary directly.** In
   [feature fitting](../../src/sequifier/io/feature_fitting.py), skip moments
   and observed-category collection for these columns. Generate `id_maps`,
   string `categorical_label_types` and `n_classes` from the thresholds.
   Exclude these features from early `cast_input_columns` calls, including
   folder workers, static and depth processing.
3. **Encode once.** Use a vectorized right-sided search over the sorted
   thresholds plus the first user ID in the shared
   [fitted transform](../../src/sequifier/io/preprocessing.py). Apply the
   existing mask and output cast. Training and generation consume stored
   IDs directly. Decoding returns the bin label. A caller requiring the
   original measurement must get a clear error because binning is lossy.
4. **Freeze the partition.** Store `discretization_config` in
   [FeatureTransforms](../../src/sequifier/config/metadata.py) so that selected
   feature signatures, indexed views and exported interfaces carry the exact
   thresholds. Two datasets with identical ID maps but different boundaries
   are incompatible for that feature. Old metadata defaults to an empty map.
   With `metadata_config_path`, inherit the saved rules and reject conflicting
   declarations. Fresh raw inference uses those same rules automatically.

## Acceptance checks

- Compare values immediately below, at and above each NVIDIA threshold,
  plus negative amounts and a held-out top bin. With a threshold of 0.5
  and `Int32` output, 0.49 and 0.51 must receive different IDs.
- Compare one file with multiple shards, windows with indexed storage, and
  fresh raw inference with prepared inputs after a JSON and model round trip.
  Include masked rows, static values, empty depth slots and an ordinary real
  feature that still normalizes.
- Reject conflicting rules and mismatched partitions, including a change
  from 50 to 51 with all other thresholds unchanged. Existing configurations
  must retain their current outputs.

## Possible extension

Keep the per-column object so a later release can accept a fitted rule such
as `{strategy: quantile, num_bins: 32}` in place of `thresholds`. Fit on
unmasked training observations across all shards by default, honor
`normalize_on_all_data`, and persist the resolved thresholds. This keeps
inference identical. Defer that option until the project chooses a memory
budget and tie policy for quantiles. Log-spaced or domain-specific thresholds
can already be supplied explicitly under this proposal.
