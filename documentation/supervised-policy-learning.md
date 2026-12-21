# Supervised models and policy learning

A policy binding attaches a task to existing model targets. It preserves interfaces,
weights, codecs, normalization, forward attention and decoder geometry; it does
not automatically add inputs or replace a pretrained decoder. Start from an
ordinary supervised PT artifact or supported run checkpoint:

```yaml
initialize_from: models/supervised.pt
policy_bindings:
  default:
    actions:
      mode:
        type: categorical
        values:
        - 'off'
        - 'on'
      price:
        type: real
        scale:
          fixed: 0.5
```

Add datasets/phases as in the [policy guide](policy-learning.md). With the default
`actor_initialization: attach`, a separately declared model must agree with the
artifact. Bind actions to temporal targets. A `static_readout` target describes
the whole sequence and cannot serve as a policy action.

Omitted categorical `values` select the available labels in decoder order.
The policy excludes `[unknown]`, `[other]`, `[mask]` and hash buckets, even when
the supervised decoder includes them. Explicit values must match the fitted
labels and their scalar type. For example, a target with integer labels `0` and
`1` accepts those actions even if the decoder stores them at IDs `3` and `4`.
The policy accepts decoder IDs directly only when the target has no fitted map.
Selecting a subset of the decoder is reported as an adaptation.

For each real action, set `scale` to `model` or `{fixed: ...}`. The scale is
the Gaussian standard deviation before any bound transform. For bounded
actions this is in latent units, so a fixed scale can produce different
spreads in physical units near the centre and near a bound.
Learned scales belong to the interface's `prediction_distributions`, where
`scale` declares `initial`, `trainable`, `min`, and `max`. `lower`/`upper` use bijections;
`atoms` assigns exact point masses (positive probabilities summing to less than one).
Bounds change the deterministic prediction and count as adaptation. Samples retain
transform latents; external endpoints need declared atoms. `active_when` references
earlier action fields; inactive fields use `inactive_value` with zero likelihood cost.

### Reuse a backbone with new inputs and targets

Backbone repositories live at `backbones/<backbone_id>/` under
`run.project_root`. To start a new task from the latest revision, choose a
new `run.model_name` and keep the producer’s backbone ID and architecture.
Declare the ingestion, decoder, and policy binding for the new task.
For example, add the following under `model.backbone`.

```yaml
repository:
  backbone_id: shared-control
  load_policy: required
  publish: true
```

Use `if_exists` for the first producer to allow an empty repository. A fresh
run with `required` fails if the revision is missing. The run loads the backbone
weights and initializes its own interfaces. An explicit `initialize_from` takes
precedence. PPO and IQL retain their phase-level `history_initialization` setting.

The repository is shared across models and studies in the same project.
Replacing or purging a run leaves the revision history and latest pointer
intact. To train from scratch, omit `repository` or choose a new ID with
`load_policy: if_exists`.

Policy and mixed plans pin the starting revision. Later phases receive the
selected model from the preceding phase, and recovery uses the checkpoint even
if the repository advances. On completion, `publish: true` publishes the
backbone of the final executed phase’s selected model, including a best or
early-stopped handoff. When you append phases, the next publication builds
on the revision published by the completed phases. The run report keeps the
original starting revision in `backbone_parent_revision_id` and records the
new revision's parent in `backbone_publication.parent_revision_id`.
If another writer has advanced the repository, Sequifier leaves that revision
in place and records a compare-and-swap conflict. Use `publish: false` for a
read-only consumer.

### Initialize a fresh action decoder

When the artifact predicts different targets, use these run-level fields with an
explicit downstream `model`, `policy_bindings`, and a policy first phase.

```yaml
initialize_from: models/observation-pretrain.pt
actor_initialization: history_only
```

Use the same named interface and compatible history inputs, preprocessing,
context, attention, precision and backbone architecture. Match each history
input's cardinality and hashing rules, the raw mask column and the time
alignment column. Preserve the order of
ingestion branches, grouped inputs, structured image cells and layout axes.
Keep the same inputs marked as `observed_history` under `generation_inputs`.
Declare the downstream action targets and an untied decoder.
The artifact supplies the history encoder
and backbone weights, and the downstream model supplies the newly initialized
decoder and action distribution parameters. Set `history_initialization:
phase_start_actor` on PPO or IQL phases to also initialize their value or Q history
encoders. See the [policy guide](policy-learning.md#initialize-ppo-and-iql-from-a-pretrained-history-encoder).

Check that every input is available at decision time. Pretraining with future
context can change how well the representation works on histories available to
the policy. Compare actor-only and actor-plus-auxiliary initialization under the
same downstream data, evaluation seeds and training budgets.

Ordinary branches factor independently; autoregressive branches retain target
order and score recorded prefixes. Selecting a later autoregressive action requires
all preceding decoder targets. Composite branches and tied weights are retained.
Likelihoods sum active fields; supervised loss weights never redefine probabilities.
Independent categorical/unbounded Gaussian entropy is exact; dependent/transformed
entropy uses a score-function estimator. Deterministic selection follows sequential
argmax/locations, without claiming a global joint mode.

Inputs retain the complete scalar/static/depth/image/mask execution schema.
Prepared sources reuse depth masks and image stores; tables may contain nested
Parquet payloads. Each `feedback.<input>` entry names its `action` and optional `initial` value for the first decision.
The feedback input must have the same categorical or real role as the action.
If supplied, a real feedback initializer must be numeric. A categorical
initializer must match the action labels' type and may lie outside the
executable vocabulary.
For example, use `-1.0` for reset with action labels `[0.0, 1.0]`.
Each input retains its fitted storage dtype in offline training, online histories
and prediction. This includes `incomingActionPresent`, which uses the fitted
vocabulary for integer columns and the numeric transform for floating columns.
Real actions retain their executed values separately when normalization or
storage precision would lose information needed for replay.
Sequifier uses double precision for real actions and their transform latents.
On MPS, selection and scoring of joint actions that include real fields run
on the CPU. The model stays on MPS and receives the resulting scores there.

The policy next-action offset is 1. History ends at row `i`, and the action and
its outcome are recorded on row `i+1`. Imitation learning, preference scoring, and IQL
read the executed action from that arrival. The episode reader aligns the action
with the history before scoring. `decision_position` selects a slot within the
decoder output (the last slot by default, `-1`). The physical target row is
always one step after the decision.
Return conditioning requires an existing `__policy_return` input and known offline
tails or online `initial_desired_return`.

Supervised and policy phases share `phases`; see the
[complete mixed template](../src/sequifier/templates/train-supervised-to-policy.yaml).
Prepared and sequence/preference parts belong to `datasets`. Each phase owns
its batching and role optimization (`model` for supervised; policy roles in the guide).
All interfaces survive handoff, though shared backbone updates can affect inactive
interfaces. The coordinator preflights the plan, commits incoming artifacts, and uses
native checkpoints plus atomic completion receipts. Mixed plans share one worker environment across supervised and policy phases under local execution, DDP, or FSDP2. See the [distributed training guide](training/multi-gpu-training.md). Adjacent
phases can continue their optimizer under the [continuation rules](configs/train.md#optimization-across-phases).
Adjacent supervised phases also share compatible best-model history across optimizer resets.

Existing supervised losses retain their meanings. Real `prediction_distributions`
and `GaussianNLLLoss` opt into the shared distribution implementation; learned scales
belong to the model artifact. `task: forecast` selects point prediction from a
policy-bound artifact; `task: policy` selects policy execution. See
[inference routing](configs/infer.md#policy-model-interfaces).
Sequifier handles format validation when it loads model artifacts, trajectories,
and PPO collection records. Policy and mixed plans can also [export an executable ONNX actor](policy-learning.md#onnx-export).
