# Distributed and Multi-Node Training in Sequifier

Sequifier natively supports multi-GPU and multi-node training using PyTorch's `DistributedDataParallel` (DDP) and `FullyShardedDataParallel` (FSDP).

## Policy and mixed plans

Set `run.execution.distribution` to configure the whole plan. The existing
`run.execution.supervised.distribution` setting also applies to every phase
of a mixed plan. When both settings are present they must agree.

```yaml
run:
  execution:
    device: cuda
    distribution:
      strategy: ddp
      world_size: 4
      backend: nccl
```

For FSDP2, set `strategy: fsdp` and supply `cpu_offload: true` or
`cpu_offload: false`. Supervised phases retain their existing compilation
settings. NCCL jobs use a Gloo group on the same ranks for CPU rollout data and
recovery metadata. All hosts need shared access to input and artifact paths.

Policy batch sizes, environment-step budgets and group counts apply to the **whole job**.
Each rank independently enforces `collection.max_buffer_bytes` on its local rollout.
Four active ranks can therefore retain up to four times that configured rollout estimate. Imitation learning
divides a seeded decision order across ranks. DPO assigns both alternatives of a
pair to one rank. IQL partitions each draw by position, preserving repeats.
PPO divides each horizon across persistent per-rank simulator streams and
computes GAE within each stream. GRPO assigns complete same-start groups,
including their simulator workers, to the owning rank. Rank zero evaluates the
prescribed online seeds. Sharded peers participate in the required model forwards.

Resume with the same world size. The native policy checkpoint includes shared
model and optimizer state and each rank's RNG and simulator state. Rank zero
publishes the selected actor, sequence output and run manifest. Each phase summary
includes per-rank timing for the current session, working-storage estimates and
the process peak CUDA allocation. Scoring time measures host time inside active
model forwards and overlaps collection and updates.

The ten policy algorithm and strategy combinations await update-parity, recovery,
and hardware qualification.

## 1. Preprocessing for Distributed Supervised Training

For materialized windows, use a folder of PT or Parquet shards for each
split. Single-file CSV and Parquet parts are rejected. For PT shards, add
both settings to `configs/preprocess.yaml` and rerun preprocessing.

```yaml
merge_output: false
write_format: pt
```

For Parquet shards set `write_format: parquet` with `merge_output: false`.
Monitor CPU and RAM use when combining Polars threads with multiple workers
per rank. Indexed datasets use their own loader and do not require conversion
to window shards. See `sequifier docs resource-controls` for per-rank budgeting.

## 2. Configuration: `train.yaml`

This fragment shows four GPUs using FSDP and PT shards. Set `world_size` to the total number of worker processes for your job.

In your `train.yaml`, configure `run.execution.supervised.distribution` and each prepared part’s `read_format`:

```yaml
run:
  execution:
    device: cuda
    supervised:
      distribution:
        strategy: fsdp
        cpu_offload: false
        world_size: 4
        backend: nccl
      compilation:
        torch_compile: inner
datasets:
  events:
    sources:
      train:
        read_format: pt
        metadata_config_path: data/events/metadata.json
        type: prepared
```

When shards do not divide evenly across ranks, Sequifier pads shorter ranks
with repeated samples to align steps. Padding is masked out of the loss.

For DDP, change `strategy` to `ddp`, remove `cpu_offload` and choose
`torch_compile: none` or `outer`. FSDP accepts `none` or `inner`. With
[proportional mixing](../configs/train.md#proportional-source-mixing), all
ranks select the same view at each microbatch. The synchronized microbatch
counts once toward `budget.batches_per_epoch`, regardless of world size.
If a view starts another pass to meet its quota, real samples from that
pass contribute to the loss again.

## 3. Launching the Training Job

How you launch the training depends on whether you are using a single machine with multiple GPUs, or multiple machines (nodes) connected over a network.

### Scenario A: Single-Node, Multi-GPU

If you are running on a single machine that has multiple GPUs (e.g., an AWS EC2 instance with 4x A100s), Sequifier can handle process generation internally using `torch.multiprocessing.spawn`.

You simply run the standard command:

```bash
sequifier train configs/train.yaml

```

Sequifier will read the `world_size` config parameter and automatically spawn that exact number of worker processes.

### Scenario B: Multi-Node, Multi-GPU (HPC / Slurm)

Sequifier cannot automatically spawn Python processes across physical network boundaries. For multi-node training, you must use an external cluster manager (like Slurm) combined with PyTorch's `torchrun` utility.

When `sequifier` detects `torchrun` environment variables (like `RANK` and `WORLD_SIZE`), it bypasses its internal spawner and attaches to the distributed network established by the cluster. In that mode, the environment `WORLD_SIZE` is used.

For example, allocate two nodes with four GPUs each in Slurm. Use one
`torchrun` launcher per node and four workers per launcher. Set `world_size: 8`
in the training configuration and supply a reachable `MASTER_PORT` for this job.

```bash
#!/bin/bash
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4

master_host=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
srun --ntasks="$SLURM_NNODES" --ntasks-per-node=1 \
  torchrun --nnodes="$SLURM_NNODES" --nproc-per-node=4 \
  --rdzv-backend=c10d --rdzv-id="$SLURM_JOB_ID" \
  --rdzv-endpoint="${master_host}:${MASTER_PORT:?set a reachable job port}" \
  --no-python sequifier train configs/train.yaml
```

### Important Considerations for Multi-Node

* **Batch size** in supervised phases is per process. If `batch_size` is 100 and `world_size` is 32, a full synchronized backward pass covers 3,200 samples. A full update covers `batch_size * world_size * accumulation_batches` samples. Dataset changes and epoch ends can close a partial accumulation group.
* **Learning Rate:** You may need to scale your `learning_rate` up if you drastically increase your global batch size via distributed training.
* **Data Access:** All nodes must have access to the same shared filesystem (e.g., NFS, GPFS) where the `project_root` and the sharded preprocessing output are stored.
