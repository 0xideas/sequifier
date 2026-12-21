# Policy learning

Save your policy config as `configs/train-policy.yaml` and run
`sequifier train configs/train-policy.yaml`. All algorithms use
`phases`. Model interfaces and datasets follow the [training reference](configs/train.md).
[Artifact transfer](supervised-policy-learning.md) covers joint real/categorical
actions and mixed supervised/policy plans.

## First offline policy on CPU

In a project created with `sequifier make`, save this table as `data/cues.csv`.
The action on row 1 is the response to the cue on row 0. Leave the first
action of each new sequence empty. No rewards or simulator are needed for
imitation learning.

```text
sequenceId,itemPosition,cue,action
1,0,-1.0,
1,1,1.0,left
1,2,-1.0,right
2,0,1.0,
2,1,-1.0,right
2,2,1.0,left
```

Save the following as `configs/train-policy.yaml`. This small example trains
on both demonstrations. For a held-out evaluation, collect more episodes and
partition them as described under Offline data.

```yaml
run: {model_name: cue-policy}
model:
  execution: {context_length: 4}
  backbone:
    architecture:
      model_dim: 16
      num_layers: 1
      attention: {num_heads: 2}
      feed_forward: {hidden_dim: 32}
  interfaces:
    actor:
      input_columns: [cue]
      target_columns: [action]
      ingestion: {type: embedding, output_dim: 16}
      decoder: {type: linear, prediction_length: 1}
      categorical_decoder_special_tokens: {action: []}
policy_bindings:
  actor:
    actions:
      action: {type: categorical, values: [left, right]}
datasets:
  demos:
    sources:
      recorded: {type: sequence, paths: [data/cues.csv]}
phases:
  imitate:
    algorithm: policy_imitation
    sources: [{source: demos.recorded}]
    budget: {epochs: 1}
plan: [imitate]
```

Save the prediction request as `configs/infer-policy.yaml`.

```yaml
task: policy
artifact: {paths: [models/cue-policy.pt]}
input: {layout: raw, path: data/cues.csv}
output: {output_probabilities: true}
```

```bash
sequifier train configs/train-policy.yaml
sequifier infer configs/infer-policy.yaml
```

Inspect `outputs/predictions/cue-policy/part-000.csv` and
`outputs/predictions/cue-policy/probabilities/action/part-000.csv`.
History through position 2 yields a decision for position 3, even though
the input ends at 2. These predictions illustrate alignment. They use the
training observations and cannot measure generalization.

## Authoring and optimization

`policy_bindings` maps interface names to action declarations, including runs
with one interface. `model.execution` owns context geometry; interface input
contracts own frozen normalization; datasets own raw split policy. `run` owns
resources, reproducibility and recovery. Phases own learning, trainability,
optimization, evaluation, stopping, snapshots and `model_selection.handoff`.
See the [ownership reference](configs/ownership.md).

| Algorithm | Required budget/data | Trainable roles |
| --- | --- | --- |
| `policy_imitation` | `budget.epochs`, `sources` | `actor` |
| `iql` | `budget.iterations`, transition `sources` | `actor`, `value`, `critic` |
| `dpo` | `budget.iterations`, preference `sources` | `actor` |
| `ppo` | `budget.env_steps`, `collection.env_steps_per_iteration`, `collection.environment` | `actor`, `value` |
| `grpo` | `budget.groups`, `collection.max_steps`, `collection.environment` | `actor` |

Each role defaults to Adam, learning rate `0.0003`, gradient clip `1.0`, and
`ConstantLR` with factor `1.0`, total iterations `1`. Optimizers accept constructor
arguments; grouped optimizer plans set their own rates. Policy schedulers advance
on optimizer steps; plateau/compound schedulers are unsupported. `OneCycleLR.total_steps` is derived from the phase budget;
an explicitly supplied value must match that budget. Unknown roles fail validation.

Imitation learning, DPO and GRPO default to `batch_size: 32` and `accumulation_batches: 1`.
Accumulation uses actual example counts, including partial batches. Imitation
learning enables configured dropout during optimization and switches to evaluation
mode for validation. DPO and GRPO keep stochastic layers disabled during optimization.

For causal imitation learning with an end-of-history action binding, `batch_size` counts
history windows. Each forward scores the recorded joint action at every
executable decoded position in the window. An indexed split supplies the window
coordinates. Raw episodes use virtual windows of context length plus one.
In both cases, saved seed observations and their incoming actions can supply
history before the first decision. They contribute no scored actions.
Overlapping windows count separately because the same action can have different
preceding observations. If placement or decoder support skips a decision,
one full-history example fills that gap. The optimizer averages over scored
actions in the update, not over windows. The training data contract records
the number of unique decisions, scored occurrences and supplemental windows.

Imitation learning validation scores each action once on its rollout
history. Noncausal models and bindings to an earlier decoder position also use
that one-decision history for training. IQL samples transitions, DPO scores
each decision in the preference span once, and PPO and GRPO replay collected
decisions; none of those objectives acquire extra terms from overlapping windows.

Imitation learning evaluates and checkpoints at epoch boundaries by default.
Configure `evaluation.cadence` and `checkpoints.latest` independently with
`{epochs: N}` or `{iterations: N}`. Choose either epochs or iterations for
retained snapshots under `checkpoints.keep`. DPO, PPO, GRPO and IQL default to
a rolling checkpoint every ten iterations. Intermediate phases always save
resumable handoffs. The final phase updates the rolling checkpoint on completion
unless `run.recovery.save_final_checkpoint` is false. Omit `evaluation` for a phase that only
trains and hands off its last weights. When enabled, evaluation runs at its own
cadence and on the final update. Best selection and early stopping require an
evaluation monitor.

Best handoff keeps the earliest finite best on ties. Consecutive policy phases
carry that candidate forward when they share an actor representation and an
evaluation contract. Offline phases compare the held-out data and scoring
settings, including reference weights and beta for DPO. Online phases compare
the evaluation environment, seeds, episode limits, action selection, and score
definition. Set `model_selection.scope: phase` to start a fresh best history.
`handoff: last` still passes the latest weights, and stopping patience remains
phase-local. The report's `provenance.selected_phase_index` identifies the phase
that produced the selected weights.

See [continuation rules](configs/train.md#optimization-across-phases) for
`optimizer_state: continue`; its default is `reset`.

## Offline data

Sequence sources accept CSV or Parquet observation rows, a sequence
manifest, or a prepared split. Both supervised and policy phases can use the split
manifests from any `prepare_policy` output layout or from supervised preprocessing
with `storage: indexed` and `output_path`. Supervised phases require stored
features. If a split marks `__policy_return` as derived, exclude it from the
supervised interface. Policy phases compute it from episodes using their
return settings.

Declare the observation and static column names under `source.columns` when
importing a table without a model. Each sequence
starts at zero and ends with the genuine final observation. Every position
after zero carries the complete action that produced its observation. Optional
`reward`, `terminated`, and `truncated` columns describe that same transition.
The history through row `t` predicts the action on row `t+1`. Termination disables
bootstrap. A truncation retains its observed successor.

At position zero, a reset has no incoming action. A continuation can carry
the action that led to its first observation. When present,
`incomingActionPresent` records this distinction. Use `0` or `false` for a reset
and `1` or `true` for an arrival. A reset can have placeholder values in the
action columns. An arrival requires a complete action, including any genuine
zero values. For raw tables without the flag, leave all action fields null
at a reset. Preparation tracks presence before encoding or filling those
fields. Hiding an observation leaves its incoming action available.

When replaying a rollout, a policy that uses action feedback or
`incomingActionPresent` needs the recorded incoming action for each retained
observation after the reset. This includes the first table row when saved
seed observations precede it. For table predictions, observation-only policies
ignore recorded actions in both the table and saved seed history. A policy
that needs only `incomingActionPresent` can use the presence flag without
the command values.

Offline training can use a prepared split directly when the model shares
its fitted vocabulary. Visible observation and static inputs can contain
`[other]`, hash buckets and discretization bins. Importing those records
into a raw sequence dataset requires the original labels. Recorded actions
always need to identify concrete values in the policy's action space.
Active real actions must lie within their declared bounds, including the
endpoints. When an `active_when` condition fails, the recorded command must
equal `inactive_value`, even if that value lies outside the active range.
Likelihood scoring can impose additional restrictions at the endpoints.

Use `source.action_columns` to map logical actions to physical columns.
Unspecified actions keep the recording's column names. In a plain table,
they default to the logical names. Each action needs its own column. When a
manifest or indexed source declares the action columns, a mapping can reorder
them and must use the full recorded set. The executed value, replay metadata
and seed history follow the selected column.

Use `sequenceName` for a stable episode label and `groupId` for related episodes.
Forecast predictions used as actions require `action_semantics: executed_predictions`.

Setting `partition.validation_fraction` generates train and validation views from sequence IDs, the configured seed, and declared groups. Explicit `evaluation.sources` uses the selected records directly. Codecs and moments are fitted on training coverage. Indexed storage and bounded episode caches are shared across phases;
windows are constructed on demand. `import_sequences` checks recorded actions
against the policy binding before publishing a canonical raw Parquet observation
table and its manifest. This includes any incoming action on the first row
and actions in the supplied history. See the
[import example](example_inputs/configs/import-policy-sequences.yaml).

Imitation learning and IQL require disjoint training and evaluation `sequenceId`
and `groupId` values across explicit sources and generated partitions. Sequifier
also rejects indexed evaluation episodes used to fit the frozen metadata.
Episodes with distinct IDs may contain identical observations and actions.
Use a shared `groupId` to keep related episodes together across manifests.

Set `sampling_order: global` on a `policy_imitation` phase to shuffle training
examples across episodes without replacement each epoch. Each example is a
decision or a causal window, depending on the training view. The default,
`episode_grouped`, shuffles episodes and then their examples for disk locality.
Both orders preserve the time order inside each history.

Imitation learning minimizes joint expert-action NLL by default. For continuous actions,
set the phase's `loss.criterion` to `L1Loss`, `MSELoss`, or `HuberLoss` (delta 1).
Regression compares the deterministic rollout command to the recorded expert command
after the actor applies its action transforms. Both commands use the interface's
target normalization when available and action units otherwise. Set
`coordinates: unit_interval` to scale each command by its declared action bounds.
Regression supplies no gradient for Gaussian scale. Use deterministic selection
for deployment or configure a fixed action scale for sampling.

For a chunk recorded as named scalar action fields at each decision, list the
fields for each horizon in order, starting with the current step. For example:

```yaml
loss:
  criterion: L1Loss
  coordinates: unit_interval
  horizons:
    - {fields: [x0, y0], weight: 1.0}
    - {fields: [x1, y1], weight: 0.5}
  reduction: fixed_mean
```

An explicit signed `offset` selects which episode positions are valid for
that horizon. Omit it to use the zero-based slot index. By default the named
fields already contain the aligned labels. For regression, use `source_fields`
to gather labels directly from the indicated decision. Each destination
still needs a declared action field and a valid recorded command in the dataset.
Gathering leaves recorded feedback unchanged.

```yaml
loss:
  criterion: L1Loss
  horizons:
    - {fields: [past_x, past_y], offset: lookback, source_fields: [x, y]}
    - {fields: [prev_x, prev_y], offset: -1, source_fields: [x, y]}
    - {fields: [x, y], offset: 0}
    - {fields: [next_x, next_y], offset: 1, source_fields: [x, y]}
```

`offset: lookback` requires [phase lookback](configs/train.md#training-input-augmentation)
and uses the same past step as the sampled inputs. For this paired objective,
validation uses the integer midpoint of the range for both inputs and labels.
For example, 5 through 15 gives a validation lag of 10. Phases can share a best
validation score only when this lag and the column and image mappings agree.

Each horizon averages its field losses and multiplies by its weight (default 1).
Horizons before the first or after the last eligible decision contribute zero.
For return-conditioned imitation with a finite horizon, this excludes labels
beyond that horizon even if the recording continues. Per decision,
`fixed_mean` divides by the configured number of horizons, while `valid_mean`
(the default) divides by the number within the episode. The phase averages
these decision losses. Without a horizon layout, regression averages all fields
at the current step. Setting the same layout with `criterion: NLLLoss` applies
the same weighting and reduction to the field NLLs.

For `NLLLoss`, every action used to predict another field must be available
whenever that field is scored. This applies to autoregressive decoder prefixes,
horizontal feedback and `active_when` conditions. The prerequisite's offset must
lie between zero and the dependent field's offset, inclusive. For example, a
field at offset `-2` may depend on offsets `0`, `-1` or `-2`. A field at offset
`0` may only depend on other fields at offset `0`. Sequifier rejects incompatible
layouts before training so padding cannot influence the likelihood.

Imitation learning monitors the matching validation loss (`validation_action_nll`,
`validation_action_l1`, `validation_action_mse`, or `validation_action_huber`)
with direction `min`. IQL monitors `validation_action_nll` and DPO monitors
`validation_dpo_loss`. Return conditioning requires rewards and a known tail
through true termination or an explicit finite return horizon. The label at
`t` includes `r_t`. Policy preparation fails when required rewards are
missing. With rewards present, it excludes targets whose tails are unknown.

IQL requires complete `reward`, `terminated` and `truncated` columns. True
termination stops bootstrapping. With the default `return_conditioned: false`,
IQL ignores `returns.finite_horizon` and bootstraps truncated transitions from
the final observed successor. With `return_conditioned: true`, a configured
finite horizon also stops bootstrapping and excludes later decisions. Only the
actor receives the recorded returns. IQL masks them throughout the histories
used by the value and Q networks.

IQL samples uniformly with replacement,
fits expectile V and twin Q-functions, updates target Q-functions with Polyak
averaging, and weights actor NLL by
`min(exp(inverse_temperature * (min(target_Q1,target_Q2)-V)), max_advantage_weight)`.
Defaults: `batch_size: 64`, `gamma: 0.99`, `expectile: 0.7`,
`inverse_temperature: 3`, `max_advantage_weight: 100`, `target_update_rate: 0.005`,
and a checkpoint interval of ten iterations. With evaluation enabled, held-out
action NLL ranks actor weights. Critics are fresh per phase and are not exported.

## DPO preferences

A preference manifest declares `format: sequifier.preference-pairs` and
`pairs`. Each pair has `pair_id`, `context_id`, optional `group_id`, and
`chosen`/`rejected` spans `{source, episode_id, start, end}`. Bounds are zero-based,
start-inclusive/end-exclusive within loaded episode rows. Each span must resolve to one eligible episode in its source. Rewards do not imply preferences.

The chosen and rejected branches must present the same input history at the
first scored decision. Sequifier compares the full policy context window,
including static inputs, masks and configured action feedback. With
`return_conditioned: true`, the recorded return-to-go must also match at every
visible position in that window. Sequifier rejects mismatched pairs before
training. Later decisions use each branch's own history.

Generated preference partitions keep pairs together when they share a
`context_id`, a declared group, or a sequence on either branch. These links
are transitive. Even disjoint spans of the same episode stay together
because fitting uses the episode and each decision can
depend on earlier rows. Explicit training and evaluation views must also keep
these groups separate. DPO evaluation also excludes sequences and groups used
for earlier imitation learning, IQL or DPO training in the same plan, and
contexts used for earlier DPO training. A common seed alone does not align
episode and preference partitions. If they overlap, preparation fails.
Use explicit views drawn from a shared split to keep the holdout disjoint.

DPO minimizes `-logsigmoid(beta * (chosen_log_ratio - rejected_log_ratio))`.
For each action field at each valid decision, Sequifier subtracts the reference
log likelihood from the actor log likelihood in float64, then sums these
differences over the span. Pairs have equal weight regardless of length.
The defaults are `beta: 0.1` and `scoring_chunk_size: 64`.
Two-pass chunked backward preserves the scalar derivative
while bounding activation memory. Optional `evaluation.sources` selects held-out
preference manifests.

DPO and GRPO default to `reference: {source: phase_start}`; an artifact reference
uses `{source: artifact, path: ...}`. Artifact references must pass the same
model compatibility checks as actor initialization, including horizontal target
group assignments. References are independent frozen snapshots.
Embedded checkpoint references survive removal of their original files;
a still-present changed reference is rejected.

## Online adapters

For direct training from raw sequences, declare bounded categorical observation or
static inputs under `model.interfaces.<name>.input_contract.cardinality_config`.
For example, `{place: {min_count: 3, hashing: {num_buckets: 16}}}` keeps frequent
labels and hashes the rest. The first offline fitting phase owns the vocabulary.
Prepared sources carry their fitted rules in metadata.

Every label in a categorical action's `values` must have the same scalar type.
An explicit sequence source `units` mapping must match the policy binding, including
an explicitly empty mapping. Rollout data carries the producing policy's units.

Declare each training adapter in `environments.<name>` with `factory`, `config` and `units`. PPO and GRPO select the training adapter in `collection.environment`. To score separate evaluation episodes, declare their adapter in `evaluation.environment`. A standalone inference rollout supplies the adapter declaration in `rollout.environment`.
Factories receive `config` as keyword arguments. Adapter-reported units must match
the configuration. Custom adapters subclass `OnlineEnvironmentAdapterBase` from
`sequifier.rl_api` and supply a nonempty `implementation_id` on the adapter.
Sequifier checks that identity when resuming a run. The same module exports
`EnvironmentCapabilities`, `OnlineResetResult`, and `OnlineStepResult`.

Adapters implement `reset(seed)`, `step(named_domain_actions)` and `close()`;
policy rollout also requires `reset_from_observation(initial, seed)`.
Reset results provide observations/static inputs/units. Step results provide reward,
separate termination/truncation booleans, successor observation and optional success.
Every step, including termination, must return its actual successor before resetting the environment.

Capabilities declare seeded reset, exact snapshot support and group-start support.
Exact PPO recovery requires `snapshot_state()`/`restore_state()` including simulator
RNG. GRPO requires `create_group_start(seed)` and `reset_group(token, rollout_seed)`;
all group members restore the same portable token with independent future streams.
Exact GRPO recovery requires reproducible group starts. Evaluation factories must
create independent adapters. The [control adapter](../src/sequifier/rl/control.py)
is a complete local example.

## Initialize PPO and IQL from a pretrained history encoder

Set `history_initialization: phase_start_actor` on a PPO or IQL phase with
`optimizer_state: reset`. PPO initializes its value encoder from the incoming
actor. IQL initializes the value and both Q encoders from that same actor. Each
network owns an independent copy of the transformer and input encoders. The
scalar heads and the two Q action encoders start fresh, and each target Q starts
as a copy of its corresponding critic.

With `initialize_from`, the first phase receives the pretrained actor. Later
phases use the actor selected at the preceding handoff. The default
`history_initialization: random` uses fresh value and Q encoders. A phase with
`optimizer_state: continue` restores the preceding networks and optimizer state.

The transferred history parameters follow the phase’s usual trainability rules.
An optimizer plan can fine-tune the backbone at a lower rate than the heads.
For example, put the following under a PPO or IQL phase's `optimization` and
use the same grouping for `actor` or IQL's `critic` role as needed.

```yaml
value:
  optimizer:
    groups:
    - id: backbone
      select: {module: backbone}
      optimizer: {name: Adam}
      learning_rate: 0.00003
    - id: remaining
      select: otherwise
      optimizer: {name: Adam}
      learning_rate: 0.0003
```

See [supervised models and policy learning](supervised-policy-learning.md) for
initialization from artifacts whose decoder predicts different targets.

## PPO and GRPO

PPO seals one rollout generation, computes boundary-aware GAE, then optimizes
clipped actor and independent V objectives. Truncation bootstraps from the final
successor without carrying GAE across reset. Collection horizons retain live history.
Defaults: `optimization_epochs: 4`, `batch_size: 64`, `accumulation_batches: 1`,
`gamma: 0.99`, `gae_lambda: 0.95`, `clip_epsilon: 0.2`, `value_coefficient: 0.5`,
`entropy_coefficient: 0.01`, `normalize_advantages: true`, `reward_scale: 1`.
Optional `value_clip_delta` clips V changes; `old_policy_target_kl` stops old-policy drift.
`allow_partial_rollout: true` executes the remaining budget exactly; false requires
divisibility. Set `collection.output: {}` to publish a sequence manifest and its
Parquet parts. A later phase using `type: rollout` can also consume the rows
privately when you omit `collection.output`.
Set `collection.output.include_scores: true` to include PPO or GRPO scores in the
`__collection` column.
If raw observations need a wider numeric type across checkpoints or ranks,
publication writes compatible copies of the affected parts. Earlier checkpoints
keep their original parts. Conversions that would lose integer precision fail.

GRPO seals complete same-start groups before updating an actor-only model.
Scores sum scaled rewards through termination, truncation or `max_steps`.
PPO and GRPO accumulate targets and scores and normalize advantages in double
precision. Tied scores give exactly zero centered advantages. The optimizer
receives FP32 targets and advantages.
`A_i = (R_i-mean(R))/(population_std(R)+advantage_epsilon)`.
Its loss averages equally over trajectories, then over their decisions:
`-min(r*A, clip(r)*A) + reference_kl_coefficient*(exp(d)-d-1)`, where
`r=exp(log_pi-log_pi_old)` and `d=log_pi_ref-log_pi`.
Defaults: `collection.group_size: 4`, `collection.groups_per_iteration: 1`, `optimization_epochs: 4`,
`advantage_epsilon: 1e-6`, `clip_epsilon: 0.2`, `reference_kl_coefficient: 0.04`,
`reward_scale: 1`, `scoring_chunk_size: 64`. Optional `old_policy_target_kl` limits
old-policy drift separately. The sampled reference penalty is not exact current-policy KL.
Before the first update on each rollout, PPO and GRPO check that every replayed
action's log probability differs from its collected value by at most `1e-4`.

`budget.max_env_steps` uses a conservative complete-group bound. GRPO discards a
failed collection without retrying it. When ranks coordinate a collection failure,
the error reports the total actions attempted across all ranks, including those
that finished their groups. Both online algorithms
default to `collection.max_buffer_bytes: 536870912` and reject stale/reused buffers.

Image encoders accept `microbatch_size` (default `16`) independently of GRPO's
`scoring_chunk_size`. Smaller image microbatches reduce peak frozen-backbone
activation memory without changing policy optimizer-step boundaries. GRPO
collection runs sequentially in the training process. Iteration metrics report
collection seconds, collected environment steps per second, update seconds and
evaluation seconds.

GRPO collects in-process by default. Set `collection.parallel.workers` to two or more to spawn persistent simulator processes and batch actor/reference encoding. Active workers are capped at
`groups_per_iteration * group_size`; `parallel.inference_batch_size` (default `32`)
caps each inference call. `parallel.threads_per_worker` (default `1`) bounds PyTorch intra-op
threads per simulator, and `parallel.timeout_seconds` (default `120`) sets response
deadlines from dispatch. Worker factories/configurations must be importable and
picklable; custom Python entry points require a `__main__` guard.

PPO accepts the same `collection.parallel` settings. Each rank keeps up to
`workers` live environments, capped by its share of the iteration horizon.
The learner batches action and value inference, computes advantages within each
trajectory, and normalizes over the collection. Exact checkpoints retain each
slot's environment snapshot, history, and action RNG state.

A GRPO adapter must explicitly declare `supports_parallel_group_start = True` before
workers can be enabled. This promises that a portable group token restores the
same scenario in an independent adapter instance and that `create_group_start`
depends on its seed/configuration, not the live trajectory. Existing adapters
remain valid with one worker. Construction/worker errors abort instead of silently
falling back or retrying issued actions. Pending groups are never checkpointed.
Pools close on all exit paths; unresponsive processes are terminated after a
bounded cleanup period.

Each sample has independent seed streams for actions and the environment.
Neither GRPO collector computes entropy or draws entropy samples. All samples
in an iteration use the same actor weights. Collection seals every complete
group before optimization.
Both collectors use the same group ordering, trajectory weighting, optimizer
boundaries and replay checks.
Floating-point results may vary with inference batch shape; cross-device or
cross-configuration bitwise equivalence is not promised.

Frozen image feature caching is independently opt-in through
`image_feature_cache_bytes`; see the training reference. Caches are transient,
memory-bounded and scoped to a phase. Metrics include actual simulator count and,
when caching is active, cumulative cache hits/misses and retained feature bytes.
The default disabled options are omitted from serialized contracts to preserve
existing plan/artifact identities. Enabled options are part of the resume plan.

These options do not guarantee a speedup for every workload or machine. Compare
collection steps/second, update time and peak memory against the default paths.
Increasing groups per iteration changes update frequency; compare equivalent
learning budgets. Additional workers and caches require CPU/GPU memory headroom.

Evaluation uses independent seeds/adapters, restores training modes and RNG, and
requires `environment`, `seeds`, `max_episode_steps`, `timeout_seconds` and the
main-thread POSIX timer. `action_selection` defaults to deterministic. PPO's default
monitor is `mean_completed_return`/`max`; `mean_completed_length` and `success_rate`
are supported. Censored episodes and unavailable metrics are explicit. GRPO
defaults to maximizing `score_mean`. Each episode sums individually scaled
rewards through its evaluation horizon or environment boundary, just as in training.
The mean requires a score for every seed. If the overall evaluation deadline
expires, PPO and GRPO retain episode diagnostics and continue with scheduled
checkpoints. The evaluation cannot update the best weights or advance early
stopping, regardless of the monitor. A `best` handoff still requires at least
one finite evaluation.
Online intervals count completed collection/update iterations.

For parallel seeded PPO or GRPO evaluation, set `evaluation.parallel` to
`{workers: 4, inference_batch_size: 4}`. It accepts the same per-worker
thread and response timeout settings as `collection.parallel`. Each active
seed has its own simulator slot, history and action RNG. The actor batches
their decisions on the evaluation device and the report lists episodes in seed
order. The overall `evaluation.timeout_seconds` includes worker startup.

## Policy input tensors

In Python, `act`, `evaluate_actions` and `predict_actions` interpret plain
`SequifierInputs` the same way. Supply real features in their original units
and categorical features as integer IDs from the fitted input vocabulary.
The encoder applies the fitted statistics and casts to the stored feature
dtypes. A window built by `PolicyWindowView` carries its encoding state so
the policy can reuse already transformed values.

Use boolean masks of shape `[batch, context_length]`. A false
`attention_valid_mask` entry marks left padding. A true `observation_mask`
entry hides the measurements at a valid position. Hidden real measurements
become zero in model units, hidden scalar categories use the mask ID, and
depth slots and image frames become unavailable. Static inputs, recorded
feedback and return budgets remain available.

Supply dense image tensors as `uint8` and frame masks as `bool`. In nested
table rows and environment observations, pixel values must be integers
between 0 and 255 inclusive. Frame masks accept booleans or 0 and 1.

When the interface includes `incomingActionPresent`, supply its fitted IDs
for a categorical flag or zero and one for a real flag. At a reset the
encoder uses the configured initial feedback. Without a flag, a dense
history must supply its feedback values at every valid position.

## ONNX export

To publish the selected actor after imitation learning, IQL, PPO, GRPO, DPO, or a mixed
training plan, add this setting to the training YAML.

```yaml
run:
  export:
    prediction:
      onnx: {}
```

With the default model path, a single policy interface produces
`models/<model_name>.onnx` alongside the canonical PT model. Multiple bound
interfaces produce one graph per interface, named `<model_stem>-<interface>.onnx`.
The run manifest lists the published files. Select the graph under
`artifact.paths` in a `task: policy` inference or rollout config. Both
`action_selection: deterministic` and `action_selection: stochastic` use the
same evaluation-mode graph. PT and ONNX use different sampling procedures, so
the same seed can produce different trajectories across backends.

For direct ONNX Runtime use, supply model-encoded histories in the input order
and types described by `sequifier.execution_schema` in the graph metadata.
The additional Float64 input `policy_draws` has shape `[batch, 1 + 2 * actions]`.
For deterministic inference, fill it with zeros. For stochastic inference,
set column zero to one. For each action at zero-based index `i` in the binding's
declared order, supply an independent uniform draw in `[0, 1)` at column
`1 + 2*i` and a standard normal draw at column `2 + 2*i`. Sequifier's CLI
prepares these inputs automatically.

Output `action_i` is a zero-based index into the field's declared values for a
categorical action, or a real value in physical units. The graph also emits the
joint log probability, conditional categorical probability vectors, and real
latents and mixture components for replay. The model metadata contains the
binding, field order, units and input transforms.

## Checkpoints and inference

Policy runs use the shared `RUN_CHECKPOINT` envelope with a `POLICY_RECOVERY`
payload and a `POLICY_PHASE_STATE` record for the live phase. The embedded model owns
the execution configuration. Recovery records the active interface and verifies
the ordered execution contract on load. Checkpoints also retain plan, source,
partition and adapter identities, selected phase results and transaction bindings, RNG and live phase
networks/optimization/sampler/selection state. Training and evaluation histories
are journaled under each native phase directory. Keep the journal and committed
phase models with the checkpoint so reports can be regenerated from the recorded
positions. Mixed plans also retain their phase completion receipts. See
[Training artifacts](training/artifacts.md).

Recovery tracks input file versions by filesystem metadata.
Atomic publication precedes checkpoint advancement, so completed phases never rerun.

`resume.mode: exact` validates simulator snapshots or reproducible group starts.
`reset_environments` preserves updates but reports a trajectory discontinuity.
Offline resume restores sampler/order and optimizer transactions. Neither online
mode reuses partial groups or stale samples. Final portable artifacts contain
actor execution, codecs, normalization, policy and units, without critics or references.

`load_train_config(path, {}, False)` loads/resolves the common schema;
`sequifier.train.run_training` dispatches its phases. Python APIs and environment
contracts are exported by `sequifier.rl_api` and `sequifier.training_api`.
For prediction, task routing, probability outputs and policy rollout, use the
[inference reference](configs/infer.md#policy-model-interfaces) and
[rollout guide](rollout.md). Deterministic execution, action selection and RNG seed
are independent settings; reproducibility also depends on runtime/device/order.

Model scale parameters and policy action behavior use separate schemas; see
[model prediction parameters and policy actions](configs/train.md#model-prediction-parameters-and-policy-actions).
Normalization is global or inherited from the artifact and cannot be configured
on an individual phase.
