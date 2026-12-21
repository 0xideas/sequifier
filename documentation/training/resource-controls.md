# Training resource controls

The I12 source audit found these missing effects before this change:

| Configuration | Missing behavior |
| --- | --- |
| `run.execution.supervised.data_loading.max_ram_gb` | No runtime consumer or data-loading budget. |
| `run.execution.supervised.precision.layer_autocast` | Ignored by local and DDP forward/validation; only FSDP applied mixed precision. |
| `run.execution.supervised.precision.float32_matmul_precision` | Set in the launcher, but lost in spawned training processes. |
| `run.reproducibility.enforce_determinism` | Requested deterministic algorithms in warning-only mode; false did not undo a previous true setting in the same process. |

Device, distribution, FSDP offload, compilation, layer parameter dtypes, worker
counts, concatenation limits and episode-cache sizes already have consumers on
their applicable routes. Policy-containing plans reject unsupported resource
controls. `load_full_data_to_ram` selects eager/lazy **folder** loading; single
prepared files are eager.

## Data-loading RAM

`max_ram_gb` is a positive finite budget in decimal gigabytes for prepared-data
loading in each training rank, including its loader workers. It covers all cached
training/validation loaders together, decoded data, view/order indices, static
tables, decoded-frame caches, chunk/conversion working space and prefetched
batches. It is not an operating-system limit on total process RSS: model,
optimizer, activation, interpreter and third-party allocator memory require
additional headroom. Multiple ranks each have their own budget.

Preflight estimates decoded sizes and reserves space for conversion,
concatenation and prefetching. Each loader uses the smallest window stride
and largest batch payload among the phases that use that part and split.
The payload estimate pairs each phase's batch size with its target horizon.

When targets have different validity masks, training buffers up to
`accumulation_batches` microbatches to count labels before backpropagation.
This includes mixed temporal and static targets, as well as targets with
different observation or action reset masks. Each rank reserves space for
one such group across all loaders, including any batches prepared together
on the CPU. Validation and training with a single shared mask stream batches.

Sequifier checks resident dataset storage after construction and checks
streamed shards before gathering. An over-budget plan raises `MemoryError`
with required and available sizes. To reduce memory use, choose lazy folders,
smaller shards or batches, fewer workers, or fewer accumulation batches for
mixed targets.

Lazy folders gather at most a microbatch at a time, including when view expansion
produces many logical examples from one stored chunk. Chunk loading remains
bounded by the shard size, so an individual shard must fit its working allowance.

## Policy run resource accounting

Policy run manifests include a `resource_accounting` section. Policy phase summaries
carry the cumulative snapshot in `provenance.resource_accounting`. The snapshots
show current and peak estimated bytes by category and the peak of their combined
demand at a single point in execution. A resumed invocation starts a fresh
accounting session.

Accounting covers prepared policy catalogs and partitions, decoded episode and
label caches, reconstructed scoring and update windows, rollout estimates and
archive working space, parent-side simulator request and response payloads, and
retained frozen-image features. Prepared partitions are shared through the last
phase that needs them. Each rollout is released after its update and any archive
or summary work, before evaluation begins.

`episode_cache_size` still counts episodes, `max_buffer_bytes` still uses the
algorithm's conservative payload estimates, and `image_feature_cache_bytes`
still applies to each distinct cache. A cache shared by the actor and reference
contributes once. The combined estimate is observational. Model and optimizer
storage, activations, allocator overhead, and simulator process internals are
outside its scope. The supervised data-loading budget continues to apply to
supervised loaders.

## Autocast and matrix precision

`run.execution.precision.layer_autocast` defaults to `false`. Enable it to
use BF16 for supervised forwards and policy scoring on supported devices.
Supervised phases can select FP16 autocast with an FP16 linear dtype.
`layer_type_dtypes` governs supervised parameter storage. Policy phases in a
mixed plan load the handed-off weights at their standard parameter precision. MPS autocast requires macOS 14
or newer and uses BF16. Backward runs outside autocast.

For `joint_targets`, the `linear` and `decoder` projections must use the same
dtype. Choose `float16`, `bfloat16`, `float32` or `float64`. The `decoder` dtype
defaults to `linear`. The `norm` dtype must match the projections, except that
FP16 and BF16 projections can also use FP32 normalization. Both `linear` and
`norm` default to `float32`.

Real-valued decoder outputs retain `float64` when the decoder uses that
precision. Other real outputs use `float32`. Regression losses use at least
`float32` and preserve double precision when either predictions or labels
use it. MPS uses `float32` for double-precision data.

FP16 autocast with FP32 optimizer parameters enables gradient scaling. Explicit
FP16 parameters retain the existing unscaled update protocol. The scaler is
persisted/restored with native recovery. FSDP uses its sharded mixed-precision
policy rather than a second enclosing autocast context.

`run.execution.precision.float32_matmul_precision` accepts `highest`, `high`,
or `medium` and applies before model construction on every worker.

## Determinism

`enforce_determinism: true` enables deterministic algorithms with errors for
unsupported nondeterministic operations and configures CUDA workspace policy
before seeding. False disables Torch's deterministic-algorithm requirement,
including after an earlier deterministic run in the same process. Seeds and
intentional stochastic action selection remain independent controls.
