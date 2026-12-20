"""Shared policy transactions, representation checks and phase result contracts."""

import math
import time
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Callable, Generic, TypedDict, TypeVar

import torch
from torch.distributed.tensor import DTensor

from sequifier.artifacts.model_artifact import ModelExecutionConfig
from sequifier.artifacts.reports import HandoffCandidate, PhaseResult
from sequifier.config.policy_plan import PhaseConfig
from sequifier.diagnostics import InputError
from sequifier.io.tensors import all_finite
from sequifier.planning.artifacts import setting_difference
from sequifier.rl.compilation import compile_critics
from sequifier.rl.metric_accounting import DeviceMetrics, MetricAccounting
from sequifier.rl.metrics import PolicyMetrics, training_log_due
from sequifier.rl.phase_optimization import PhaseOptimization, PhaseRoles
from sequifier.rl.policy import Policy
from sequifier.rl.role_execution import ActionForward, InferenceRounds
from sequifier.runtime.plan import cadence_due, stop_scope, timed_checkpoint_due
from sequifier.runtime.precision import PrecisionPolicy
from sequifier.runtime.pruning import pruning_requested
from sequifier.runtime.random_state import (
    capture_rng_state,
    evaluation_rng,
    restore_rng_state,
)
from sequifier.runtime.stopping import StoppingState
from sequifier.training.distributed_strategy import (
    DistributedStrategy,
    FullyShardedStrategy,
    LocalStrategy,
    on_writer,
)

if TYPE_CHECKING:
    from sequifier.rl.run_config import ResolvedPolicyRun
    from sequifier.rl.sequence_output import CollectedSequences

PhaseType = TypeVar("PhaseType", bound=PhaseConfig)
DataType = TypeVar("DataType")


def require_equal(expected, actual, field, *, ordered=False):
    """Locate the first mismatching contract field rather than a generic failure."""
    if diff := setting_difference(expected, actual, field, ordered=ordered):
        raise InputError(diff)


@dataclass(frozen=True)
class ActorRepresentation:
    execution: ModelExecutionConfig
    interface: str

    @classmethod
    def from_actor(cls, actor):
        return cls(
            ModelExecutionConfig.from_training_config(actor.execution_config),
            actor.interface_name,
        )

    def validate_actor(self, actor, field="actor"):
        actual = type(self).from_actor(actor)
        # Embedding export sites do not participate in policy training. Compare
        # against the saved sites while preserving the original sidecar identity.
        values = {
            **actual.execution.values,
            "embedding_layer_names": self.execution.values["embedding_layer_names"],
        }
        require_equal(self.interface, actual.interface, field)
        require_equal(
            self.execution.contract(), ModelExecutionConfig(values).contract(), field
        )


@dataclass(frozen=True)
class PolicyRunResult:
    policy: Policy
    phases: tuple[PhaseResult, ...]
    representation: ActorRepresentation
    model_path: str
    report_path: str
    checkpoint_path: str | None


class OptimizerContinuation(TypedDict):
    algorithm: str
    networks: dict[str, dict[str, torch.Tensor]]
    optimization: dict[str, dict]
    trainable_parameters: dict[str, list[str]]


@dataclass(frozen=True)
class PhaseExecution:
    actor: Policy
    weights: dict[str, torch.Tensor]
    result: PhaseResult
    continuation: OptimizerContinuation | None
    best: HandoffCandidate
    last: HandoffCandidate
    collection: "CollectedSequences | None" = None


@dataclass(frozen=True)
class PolicyPhaseIdentity:
    index: int
    run_seed: int
    sampling_seed: int

    @classmethod
    def resolve(cls, index: int, run_seed: int):
        return cls(index, run_seed, run_seed + index)

    def grpo_seed(self, restart):
        from sequifier.rl.collection import stream_seed

        return stream_seed(
            self.run_seed, f"grpo-phase-{self.index}-restart-{restart}", 0
        )


@dataclass(frozen=True)
class PhaseContext(Generic[PhaseType, DataType]):
    run: "ResolvedPolicyRun"
    run_id: str
    identity: PolicyPhaseIdentity
    phase: PhaseType
    actor: Policy
    data: DataType
    reference: Policy | None
    reference_identity: dict | None
    resume_state: dict | None
    commit: Callable[..., None]
    optimization: PhaseOptimization
    adapter_contract: dict
    precision: PrecisionPolicy
    metrics: "PolicyMetrics | None" = None
    continuation: OptimizerContinuation | None = None
    preserve_optimizer: bool = False
    global_step_offset: int = 0
    strategy: DistributedStrategy = field(default_factory=LocalStrategy)
    incoming_best: HandoffCandidate = field(default_factory=HandoffCandidate)
    final_phase: bool = False

    @property
    def index(self):
        return self.identity.index


@dataclass(frozen=True)
class TransactionSchedule:
    timestamp: float
    evaluate: bool
    checkpoint: bool
    final: bool


class PhaseSession:
    """Own common progress and optimization; algorithms own their update loops."""

    def __init__(self, context):
        self.context = context
        self.strategy = context.strategy
        self.rounds = InferenceRounds(self.strategy, context.precision)
        self.collection_seconds = self.update_seconds = self.checkpoint_seconds = 0.0
        roles = PhaseRoles.build(
            context.actor, context.phase, restoring=context.resume_state is not None
        )
        compile_critics(context.run.parent.run.execution.policy_compile_mode, roles)
        self.modules = roles.trainable
        self.networks = {**self.modules, **roles.frozen}
        self.mask_ids = context.optimization.masks
        context.optimization.apply_masks(roles)
        saved = context.resume_state
        field = "phase"
        if saved is None and context.phase.optimizer_state == "continue":
            saved = context.continuation
            field = "optimization"
            if saved is None:
                raise ValueError(
                    "continued phase requires the preceding optimizer state"
                )
            require_equal(
                context.phase.algorithm, saved["algorithm"], "optimization.algorithm"
            )
        if saved is not None:
            require_equal(
                sorted(self.networks), sorted(saved["networks"]), f"{field}.networks"
            )
            for role, module in self.networks.items():
                module.load_state_dict(saved["networks"][role])
        self.calls = {}
        for role, module in self.networks.items():
            entry = ActionForward(context.actor) if role == "actor" else module
            prepare = (
                self.strategy.prepare_network
                if role in self.modules
                else self.strategy.prepare_frozen
            )
            self.calls[role] = self.rounds.bind(role, prepare(entry))
        context.actor.role_call = self.calls["actor"]
        if context.reference is not None:
            reference = self.strategy.prepare_frozen(ActionForward(context.reference))
            context.reference.role_call = self.rounds.bind("reference", reference)
        self.optimization = context.optimization.optimizers(roles)
        if saved is not None:
            self._restore_optimizers(saved, field)
        self._frozen_versions: dict[torch.nn.Parameter, int] = {}
        self._check_parameters(initial=True)
        # Older checkpoints can already have scales outside the learnable range.
        self._project_action_scales(initial=True)
        self._pending_fields: DeviceMetrics | None = None
        self.sampler = torch.Generator().manual_seed(context.identity.sampling_seed)
        self.state = context.resume_state or {}
        if self.state:
            streams = self.state["rank_states"]
            if len(streams) != self.strategy.world_size:
                raise ValueError("Policy checkpoint requires its original world size")
            self.state = {**self.state, **streams[self.strategy.rank]}
        self.used_learning_rates = {}
        if context.metrics is not None:
            context.metrics.window = (
                (self.state["metric_window"] or {}) if self.state else {}
            )
        self.epoch: int | None = None
        self.transaction = self.state["transaction"] if self.state else 0
        self.final_actor: dict[str, torch.Tensor] | None = None
        self.iteration_budget = context.phase.iteration_budget(
            context.optimization.step_budget
        )
        self.stopping = (
            StoppingState(**self.state["stopping"]) if self.state else StoppingState()
        )
        self.initial_evaluated = (
            self.state["initial_evaluated"] if self.state else False
        )
        self.latest = context.phase.latest_checkpoints
        self.last_checkpoint_time = time.monotonic()
        self.monitor = (
            context.phase.evaluation.monitor if context.phase.evaluation else None
        )
        selection = self.state["selection"] if self.state else {}
        self.best = (
            HandoffCandidate(**selection["best"])
            if self.state
            else context.incoming_best
        )
        self.last_metric = selection["last_metric"] if self.state else None
        if self.state:
            for role, saved in self.state["optimization"].items():
                steps = saved["steps"]
                budget = context.optimization.step_budget
                if (
                    (not isinstance(steps, int))
                    or steps < self.transaction
                    or (budget is not None and steps > budget)
                ):
                    raise ValueError(
                        f"{role} optimizer clock exceeds committed progress/budget"
                    )
                self.optimization[role].optimizer_step = steps
            self.sampler.set_state(self.state["sampler"])
            self.restore_random()

    def _restore_optimizers(self, state, field):
        require_equal(
            sorted(self.mask_ids),
            sorted(state["trainable_parameters"]),
            f"{field}.trainability roles",
        )
        require_equal(
            sorted(self.optimization),
            sorted(state["optimization"]),
            f"{field}.optimization",
        )
        for role, update in self.optimization.items():
            require_equal(
                self.mask_ids[role],
                state["trainable_parameters"][role],
                f"{field}.trainability.{role}",
            )
            saved = state["optimization"][role]
            self.strategy.restore_optimizer_state(
                self.modules[role], update.optimizer, saved["optimizer"]
            )
            update.scheduler.load_state_dict(saved["scheduler"])

    @property
    def steps(self):
        return {
            role: update.optimizer_step for role, update in self.optimization.items()
        }

    @property
    def global_step(self):
        return self.context.global_step_offset + self.transaction

    def restore_random(self):
        if self.state:
            restore_rng_state(self.context.actor.device, self.state["random"])

    def zero_grad(self):
        for update in self.optimization.values():
            update.zero_grad()

    def _check_parameters(self, *, initial=False):
        # A phase fixes the trainability mask. Recheck a frozen weight if it
        # was replaced or modified in place after the initial load.
        versions = {}
        for role, module in self.modules.items():
            local = []
            for parameter in module.parameters():
                if parameter.requires_grad:
                    if initial:
                        continue
                elif not parameter.is_inference():
                    versions[parameter] = parameter._version
                    if self._frozen_versions.get(parameter) == parameter._version:
                        continue
                local.append(
                    parameter.to_local()
                    if isinstance(parameter, DTensor)
                    else parameter
                )
            if self.strategy.sum(int(not all_finite(local))):
                if initial:
                    raise ValueError(f"{role} has non-finite frozen parameters")
                raise ValueError(
                    f"{role} optimizer produced non-finite parameters; transaction was not committed"
                )
        self._frozen_versions = versions

    @torch.no_grad()
    def _project_action_scales(self, *, initial=False):
        # Beyond a bound the forward clamp has zero gradient, even for an
        # update that would move the scale back into range.
        actor = self.context.actor
        route = actor.network.resolve_interface(actor.interface_name)
        scales = route.prediction_scales
        if scales is None:
            return
        for name, parameter in scales.log_scales.items():
            action = actor.config.actions.get(name)
            if action is None or action.scale != "model" or not parameter.requires_grad:
                continue
            if not initial and parameter.grad is None:
                continue
            if isinstance(parameter, DTensor):
                parameter = parameter.to_local()
            parameter.clamp_(*scales.log_bounds(name))

    def step(self, *, loss_checks=()):
        # Read all pending device checks together before mutating any network.
        gradients = [
            self.strategy.clip_gradients(
                self.modules[role],
                update.gradient_policy.clip_norm or float("inf"),
            )
            for role, update in self.optimization.items()
        ]
        values = torch.stack([*gradients, *loss_checks]).tolist()
        norms = dict(zip(self.optimization, values[: len(gradients)], strict=True))
        valid_loss = all(values[len(gradients) :])
        if self.strategy.sum(
            int(not valid_loss or not all(map(math.isfinite, norms.values())))
        ):
            if not valid_loss:
                raise ValueError(
                    "non-finite imitation learning action loss or prediction"
                )
            raise ValueError("Non-finite policy gradients")
        self.used_learning_rates = {
            role: float(update.optimizer.param_groups[0]["lr"])
            for role, update in self.optimization.items()
        }
        for update in self.optimization.values():
            update.apply_optimizer()
        self._check_parameters()
        self._project_action_scales()
        for update in self.optimization.values():
            update.record_optimizer_step()
        self.zero_grad()
        return norms

    def evaluate_initial(self, evaluate, *args, **kwargs):
        evaluation = self.context.phase.evaluation
        if evaluation and evaluation.before_phase and not self.initial_evaluated:
            with evaluation_rng(self.strategy.device):
                evaluate(*args, initial=True, **kwargs)
            self.initial_evaluated = True
        self.iteration_started = time.monotonic()

    def transaction_schedule(self, final, *, epoch_end=False):
        phase = self.context.phase
        now = time.monotonic()
        latest = self.latest
        keep = phase.checkpoints.keep
        retained = self.transaction in keep.iterations or (
            epoch_end and self.epoch in keep.epochs
        )
        checkpoint = (
            retained
            or cadence_due(self.transaction, latest.iterations)
            or (
                epoch_end
                and self.epoch is not None
                and cadence_due(self.epoch, latest.epochs)
            )
            or timed_checkpoint_due(
                self.strategy, now, self.last_checkpoint_time, latest.minutes
            )
        )
        evaluation = phase.evaluation
        evaluate = False
        if evaluation is not None:
            if phase.algorithm == "policy_imitation" and (
                evaluation.cadence is None or evaluation.cadence.epochs is not None
            ):
                assert self.epoch is not None
                evaluate = final or (
                    epoch_end
                    and cadence_due(self.epoch, phase.evaluation_interval_epochs)
                )
            else:
                evaluate = cadence_due(
                    self.transaction, phase.evaluation_interval_iterations, final=final
                )
        return TransactionSchedule(now, evaluate, checkpoint, final)

    def observe(self, metric, *, elapsed_seconds, **record):
        assert self.monitor is not None
        if self.context.metrics is not None:
            values = {**record, self.monitor.metric: metric}
            self.context.metrics.record(
                self,
                values,
                elapsed_seconds=elapsed_seconds,
                validation=True,
                primary=self.monitor.metric,
                initial=self.transaction == 0,
            )
        metric = self.strategy.broadcast(metric)
        if metric is not None and not math.isfinite(metric):
            raise ValueError(f"non-finite selection metric {self.monitor.metric}")
        self.last_metric = metric
        self.best = self.best.observe(
            metric,
            self.transaction,
            self.monitor.direction,
            lambda: self.strategy.capture_model_state(self.context.actor.network),
            phase_index=self.context.index,
        )
        if self.transaction > 0:
            self.stopping.observe(
                self.context.phase.stopping,
                metric,
                self.monitor.direction,
                self.transaction,
            )

    def evaluate_sources(self, size, evaluator, **progress):
        """Score each held-out item once. Selection always uses the pooled population."""
        assert self.monitor is not None
        refs = self.context.phase.data_sources.evaluation
        sizes = self.context.data.validation_sizes or (size,)
        if sum(sizes) != size:
            raise ValueError(
                "Held-out source counts disagree with the evaluation dataset"
            )
        pooled = MetricAccounting()
        start = 0
        started = time.monotonic()
        for ref, count in zip(refs, sizes, strict=True):
            source_started = time.monotonic()
            indices = range(
                start + self.strategy.rank, start + count, self.strategy.world_size
            )
            with self.rounds.scope():
                local = evaluator(indices)
            source = local.reduced(self.strategy)
            pooled.merge(source)
            start += count
            if len(refs) > 1 and self.context.metrics is not None:
                observation = dict(
                    source.observation(self.context.actor),
                    evaluated_items=count,
                    **progress,
                )
                elapsed = time.monotonic() - source_started
                self.context.metrics.record(
                    self,
                    observation,
                    validation=True,
                    primary=self.monitor.metric,
                    source=ref,
                    initial=self.transaction == 0,
                    elapsed_seconds=elapsed,
                )
        observation = pooled.observation(self.context.actor)
        self.observe(
            observation[self.monitor.metric],
            elapsed_seconds=time.monotonic() - started,
            **observation,
            evaluated_items=size,
            **progress,
        )

    def _collect_training_fields(self):
        if self._pending_fields is None:
            return
        # Every rank participates, including ranks with no local decisions.
        fields = self._pending_fields.take().reduced(self.strategy)
        self._pending_fields = None
        if self.context.metrics is not None:
            self.context.metrics.merge_fields(fields)

    def complete_update(
        self,
        *,
        final,
        training: dict | Callable[[], dict],
        evaluate,
        fields: DeviceMetrics | None = None,
        checkpoint=None,
        online=False,
        rollout_diagnostics=None,
        epoch_end=False,
    ):
        self.transaction += 1
        elapsed = time.monotonic() - self.iteration_started
        schedule = None
        evaluation_seconds = 0.0
        if online:
            schedule = self.transaction_schedule(final, epoch_end=epoch_end)
            if schedule.evaluate:
                started = time.monotonic()
                evaluate()
                evaluation_seconds = time.monotonic() - started
        else:
            self.update_seconds += elapsed
        metrics = training() if callable(training) else training
        if fields is not None:
            self._pending_fields = fields
            if training_log_due(self, final):
                self._collect_training_fields()
        if online:
            metrics["transaction"] = self.transaction
            if self.context.phase.evaluation is not None:
                metrics["evaluation_seconds"] = evaluation_seconds
        if self.context.metrics is not None:
            if rollout_diagnostics:
                self.context.metrics.record_diagnostic(
                    self, "collection", rollout_diagnostics
                )
            self.context.metrics.record(
                self, metrics, final=final, elapsed_seconds=elapsed
            )
        if schedule is None:
            schedule = self.transaction_schedule(final, epoch_end=epoch_end)
            if schedule.evaluate:
                with evaluation_rng(self.strategy.device):
                    evaluate()
        self.checkpoint(schedule, checkpoint)
        self.iteration_started = time.monotonic()

    def optimizer_clocks(self):
        return {f"{role}_optimizer_steps": steps for role, steps in self.steps.items()}

    def record_continuation(self, **record):
        if self.context.metrics is not None:
            self.context.metrics.record_diagnostic(self, "continuation", record)

    def evaluate_online(self, adapter, **progress):
        from sequifier.rl.ppo_evaluation import evaluate_policy

        phase = self.context.phase
        with self.rounds.scope(defer_deadline=True):
            result = {}
            if self.strategy.rank == 0:
                result = evaluate_policy(
                    self.context.actor,
                    phase.evaluation,
                    forbidden_adapter=adapter,
                    score_scale=phase.reward_scale
                    if phase.algorithm == "grpo"
                    else None,
                    expected_identity=self.context.adapter_contract[
                        f"{self.context.index}.evaluation"
                    ],
                )
                if self.context.metrics is not None:
                    self.context.metrics.record_diagnostic(
                        self,
                        "evaluation",
                        {
                            key: result[key]
                            for key in (
                                "episodes",
                                "action_selection",
                                "selection_metric",
                            )
                        },
                    )
        self.observe(
            result.get("selection_value"),
            elapsed_seconds=result.get("seconds", 0),
            **result,
            **progress,
        )

    def partition(self, indices, offset=0):
        """A valid forward on an empty rank contributes zero to the global sum."""
        first = (self.strategy.rank - offset) % self.strategy.world_size
        local = indices[first :: self.strategy.world_size]
        return (local, self.strategy.world_size) if len(local) else (indices[:1], 0)

    def optimization_state(self, *, include_steps=False):
        return {
            role: {
                "optimizer": self.strategy.capture_optimizer_state(
                    self.modules[role], update.optimizer
                ),
                "scheduler": update.scheduler.state_dict(),
                **({"steps": update.optimizer_step} if include_steps else {}),
            }
            for role, update in self.optimization.items()
        }

    def capture_actor(self):
        if self.final_actor is not None:
            return self.final_actor
        if self.state and self.state["transaction"] == self.transaction:
            return self.state["networks"]["actor"]
        if (self.best.phase_index, self.best.transaction) == (
            self.context.index,
            self.transaction,
        ):
            return self.best.require_weights()
        return self.strategy.capture_model_state(self.context.actor.network)

    def checkpoint(self, schedule, payload=None):
        # A scheduled evaluation may just have triggered early stopping.
        prune = pruning_requested(self.context.run, self.strategy)
        terminal = (
            (schedule.final or self.stopping.triggered)
            and (
                self.context.final_phase
                or stop_scope(self.context.phase.stopping, self.stopping.triggered)
                == "end_plan"
            )
            and self.context.run.parent.run.recovery.save_final_checkpoint
            and not prune
        )
        if not (schedule.checkpoint or terminal or prune):
            return
        started = time.monotonic()
        self._collect_training_fields()
        extra = payload() if payload is not None else {}
        local = {
            key: extra.pop(key)
            for key in ("collector", "environment_state")
            if key in extra
        }
        local["random"] = capture_rng_state(self.context.actor.device)
        rank_states = self.strategy.gather_for_writer(local)
        state = {
            **extra,
            "rank_states": rank_states,
            "networks": {
                name: self.capture_actor()
                if name == "actor"
                else self.strategy.capture_model_state(module)
                for name, module in self.networks.items()
            },
            "optimization": self.optimization_state(include_steps=True),
            "sampler": self.sampler.get_state(),
            "selection": {"best": vars(self.best), "last_metric": self.last_metric},
            "stopping": asdict(self.stopping),
            "initial_evaluated": self.initial_evaluated,
            "trainable_parameters": self.mask_ids,
            "transaction": self.transaction,
            "metric_window": self.context.metrics.window
            if self.context.metrics
            else None,
            "reference": self.strategy.capture_model_state(
                self.context.reference.network
            )
            if self.context.reference is not None
            and self.context.phase.reference_config.source == "artifact"
            else None,
        }
        if schedule.final or self.stopping.triggered:
            self.final_actor = state["networks"]["actor"]
        if terminal:
            self.context.commit(state, terminal=True)
        else:
            self.context.commit(state)
        self.checkpoint_seconds += time.monotonic() - started
        self.last_checkpoint_time = schedule.timestamp
        if prune:
            raise SystemExit(143)

    def finish(self, clocks, provenance, *, collection=None):
        self._collect_training_fields()
        if collection is not None and self.context.phase.collection.output is not None:
            provenance = {**provenance, "sequence_manifest": str(collection.manifest)}
        if self.context.metrics is not None:
            self.context.metrics.flush(self)
        clocks = {**clocks, "global_step": self.global_step}
        scope = stop_scope(self.context.phase.stopping, self.stopping.triggered)
        if self.strategy.world_size > 1:
            provenance = {
                **provenance,
                "session_seconds_by_rank": self.strategy.gather_for_writer(
                    {
                        "collection": self.collection_seconds,
                        "update": self.update_seconds,
                        "checkpoint": self.checkpoint_seconds,
                        "scoring_forward_host": self.rounds.scoring_seconds,
                    }
                ),
            }
        phase = self.context.phase
        actor = self.context.actor.eval()
        retain_last = self.context.final_phase or scope == "end_plan"
        last = HandoffCandidate(
            self.last_metric,
            self.transaction,
            self.capture_actor() if phase.handoff == "last" or retain_last else None,
            self.context.index,
        )
        selected = self.best.select(phase, lambda: last)
        weights = selected.require_weights()
        if phase.handoff == "best" and not isinstance(
            self.strategy, FullyShardedStrategy
        ):
            actor.network.load_state_dict(weights, strict=True)
        result = on_writer(
            self.strategy,
            lambda: PhaseResult.from_phase(
                self.context.index,
                phase,
                self.monitor,
                stop_scope=scope,
                selection=selected,
                clocks=clocks,
                provenance={
                    **provenance,
                    "model_interface": actor.interface_name,
                    "trainable_parameters": self.mask_ids,
                    "resolved_seeds": {
                        "run": self.context.identity.run_seed,
                        "phase_sampling": self.context.identity.sampling_seed,
                    },
                },
            ),
        )
        continuation: OptimizerContinuation | None = None
        if self.context.preserve_optimizer and scope != "end_plan":
            continuation = {
                "algorithm": self.context.phase.algorithm,
                "networks": {
                    name: weights
                    if name == "actor"
                    else self.strategy.capture_model_state(module)
                    for name, module in self.networks.items()
                },
                "optimization": self.optimization_state(),
                "trainable_parameters": self.mask_ids,
            }
        self.rounds.modules.clear()
        actor.role_call = None
        if self.context.reference is not None:
            self.context.reference.role_call = None
        if isinstance(self.strategy, FullyShardedStrategy):
            # Leave FSDP wrappers and phase-owned optimizers behind at the handoff.
            from sequifier.rl.preparation import build_actor

            random = capture_rng_state(self.strategy.device)
            sharded_actor = actor
            actor = build_actor(
                self.context.run, device=torch.device("cpu"), initialize=False
            )
            actor.transfer_report = sharded_actor.transfer_report
            actor.ppo_policy_version = sharded_actor.ppo_policy_version
            actor.grpo_policy_version = sharded_actor.grpo_policy_version
            if self.strategy.rank == 0:
                actor.network.load_state_dict(weights)
            restore_rng_state(self.strategy.device, random)
        return PhaseExecution(
            actor,
            weights,
            result,
            continuation,
            self.best,
            last,
            collection,
        )
