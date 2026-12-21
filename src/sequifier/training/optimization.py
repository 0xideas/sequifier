"""The complete optimizer transaction for a training run."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Iterable, cast

from torch import dtype, float16, nn
from torch.amp.grad_scaler import GradScaler
from torch.distributed.tensor import DTensor
from torch.optim import Optimizer
from torch.optim.lr_scheduler import OneCycleLR, ReduceLROnPlateau

from sequifier.artifacts.run_checkpoint import OptimizationState
from sequifier.config.optimizer_config import (
    OptimizerPlan,
    resolve_plan_scheduler_arguments,
)
from sequifier.integration.callbacks import IntegrationManager
from sequifier.integration.contexts import (
    BackwardCompleted,
    GradientsClipped,
    GradientsUnscaled,
    OptimizerStepCompleted,
    OptimizerStepStarting,
    StepIdentity,
    TrainingAccess,
)
from sequifier.integration.controls import apply_training_directive
from sequifier.io.tensors import all_finite
from sequifier.model.parameter_catalog import ParameterCatalog
from sequifier.model.prediction_distribution import PredictionScales
from sequifier.optimizers.optimizers import get_optimizer_class, get_scheduler_class
from sequifier.optimizers.plan import (
    CompositeOptimizer,
    route_optimizer_parameters,
    validate_optimizer_precision,
)
from sequifier.training.distributed_strategy import LocalStrategy


@dataclass(frozen=True)
class SchedulerPolicy:
    step_on: str


@dataclass(frozen=True)
class GradientPolicy:
    accumulation_batches: int
    clip_norm: float | None


@dataclass
class TokenAccumulation:
    """Weight per-batch means by their global token counts for one update."""

    tokens: int = 0
    reference_count: int = 1
    empty_batches: int = 0

    def weight(self, count: int, optimizer: Optimizer) -> float:
        if not self.tokens:
            if not count:
                # An entirely empty window still applies its regularization once.
                self.empty_batches += 1
                return 1.0
            if self.empty_batches:
                optimizer.zero_grad(set_to_none=True)
            # Work in units of one microbatch to avoid scaling ordinary AMP
            # gradients up by the full number of tokens before backward.
            self.reference_count = count
        self.tokens += count
        return count / self.reference_count

    @property
    def divisor(self) -> float:
        if self.tokens:
            return self.tokens / self.reference_count
        return float(max(1, self.empty_batches))


@dataclass(frozen=True)
class UpdatePolicy:
    frozen_parameter_ids: frozenset[int] = frozenset()
    gradient_divisor: float = 1.0


@dataclass(frozen=True)
class StepResult:
    applied: bool
    overflow: bool
    stop_requested: bool


@dataclass(frozen=True)
class OptimizationBoundaryState:
    """Non-parameter optimization state at a completed update boundary."""

    scheduler: dict[str, Any]
    scaler: dict[str, Any]
    optimizer_step: int
    skip_next_scheduler_step: bool
    optimizer_groups: tuple[dict[str, Any], ...] = ()


@dataclass
class OptimizationRuntime:
    optimizer: Optimizer
    scheduler: Any
    scaler: GradScaler
    scheduler_policy: SchedulerPolicy
    gradient_policy: GradientPolicy
    optimizer_step: int = 0
    skip_next_scheduler_step: bool = False
    prediction_scales: tuple[PredictionScales, ...] = ()

    @classmethod
    def create(
        cls,
        training: Any,
        device: str,
        parameters: Iterable[nn.Parameter] | list[dict[str, Any]],
        *,
        parameter_catalog: ParameterCatalog | None = None,
        trainable_parameters: set[nn.Parameter] | None = None,
        accumulation_batches: int = 1,
        layer_type_dtypes: dict[str, str] | None = None,
        autocast_dtype: dtype | None = None,
    ) -> "OptimizationRuntime":
        spec = training.optimizer
        arguments = training.scheduler.arguments
        if isinstance(spec, OptimizerPlan):
            if parameter_catalog is None:
                raise ValueError("An optimizer plan requires a parameter catalog.")
            optimizer = CompositeOptimizer(
                route_optimizer_parameters(
                    spec, parameter_catalog, cast(Iterable[nn.Parameter], parameters)
                )
            )
            arguments = resolve_plan_scheduler_arguments(spec, training.scheduler)
        else:
            optimizer_class: Any = get_optimizer_class(spec.name)
            optimizer = optimizer_class(
                parameters, lr=training.learning_rate, **spec.arguments
            )
        validate_optimizer_precision(optimizer, trainable_parameters)
        scheduler = get_scheduler_class(training.scheduler.name)(optimizer, **arguments)
        modules = parameter_catalog.model.modules() if parameter_catalog else ()
        # GradScaler cannot unscale FP16 optimizer gradients. Explicitly pre-cast
        # FP16 parameters use ordinary, unscaled backward/optimizer steps.
        has_fp16_parameters = any(
            parameter.dtype == float16
            for group in optimizer.param_groups
            for parameter in group["params"]
        )
        use_scaler = not has_fp16_parameters and (
            autocast_dtype == float16
            or bool(layer_type_dtypes and "float16" in layer_type_dtypes.values())
        )
        return cls(
            optimizer=optimizer,
            scheduler=scheduler,
            prediction_scales=tuple(
                m for m in modules if isinstance(m, PredictionScales)
            ),
            scaler=GradScaler(device=device.split(":")[0], enabled=use_scaler),
            scheduler_policy=SchedulerPolicy(training.scheduler_step_on),
            gradient_policy=GradientPolicy(
                accumulation_batches=accumulation_batches,
                clip_norm=training.gradient_clip_norm,
            ),
        )

    def access(self, network: nn.Module) -> TrainingAccess:
        return TrainingAccess(
            model=network,
            parameter_catalog=ParameterCatalog(network),
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            scaler=self.scaler,
        )

    def accumulate(
        self,
        loss: Any,
        identity: StepIdentity,
        integrations: IntegrationManager,
        network: nn.Module,
        *,
        optimizer_step_due: bool,
    ) -> None:
        self.backward(loss)
        if integrations.enabled:
            integrations.emit(
                BackwardCompleted(
                    access=self.access(network),
                    identity=identity,
                    gradients_are_scaled=self.scaler.is_enabled(),
                    optimizer_step_due=optimizer_step_due,
                )
            )

    def complete_step(
        self,
        network: nn.Module,
        identity: StepIdentity,
        integrations: IntegrationManager,
        policy: UpdatePolicy,
        *,
        distributed=None,
    ) -> StepResult:
        if policy.gradient_divisor <= 0:
            raise ValueError("gradient_divisor must be positive.")
        if distributed is None:
            distributed = LocalStrategy()
        access = self.access(network)
        parameters = tuple(network.parameters())
        # Frozen gradients must never participate in AMP overflow detection.
        # Keep requires_grad intact so backward traverses frozen modules.
        for parameter in parameters:
            if id(parameter) in policy.frozen_parameter_ids:
                parameter.grad = None
        optimizer_parameters = [
            p for group in self.optimizer.param_groups for p in group["params"]
        ]
        has_gradients = any(p.grad is not None for p in optimizer_parameters)
        if has_gradients:
            self.scaler.unscale_(self.optimizer)
        for parameter in parameters:
            if id(parameter) in policy.frozen_parameter_ids:
                parameter.grad = None
            elif policy.gradient_divisor != 1 and parameter.grad is not None:
                parameter.grad.div_(float(policy.gradient_divisor))
        event = GradientsUnscaled(access=access, identity=identity)
        if integrations.enabled:
            integrations.emit(event)
        directive = integrations.directive(event)
        if directive is not None:
            apply_training_directive(
                self.optimizer, directive, scheduler=self.scheduler
            )
        clip_norm = self.gradient_policy.clip_norm
        if directive is not None:
            if directive.disable_gradient_clipping:
                clip_norm = None
            elif directive.gradient_clip_norm is not None:
                clip_norm = directive.gradient_clip_norm
        total_norm = None
        if clip_norm is not None:
            total_norm = distributed.clip_gradients(network, clip_norm)
            if integrations.enabled:
                integrations.emit(
                    GradientsClipped(
                        access=access,
                        identity=identity,
                        max_norm=float(clip_norm),
                        total_norm=total_norm,
                    )
                )
        skip = bool(directive is not None and directive.skip_optimizer_step)
        if not skip and not self.scaler.is_enabled():
            # AMP handles overflow by skipping and rescaling. Unscaled updates
            # must fail on every rank before any optimizer mutates its weights.
            finite = (
                bool(total_norm.isfinite())
                if total_norm is not None
                else all_finite(
                    g.to_local() if isinstance(g, DTensor) else g
                    for p in optimizer_parameters
                    if (g := p.grad) is not None
                )
            )
            if distributed.sum(int(not finite)):
                raise ValueError("Non-finite supervised gradients")
        if integrations.enabled:
            integrations.emit(
                OptimizerStepStarting(
                    access=access,
                    identity=identity,
                    skip_optimizer_step=skip,
                    reason=None if directive is None else directive.reason,
                )
            )
        applied = False
        if not skip and has_gradients:
            applied = self.apply_optimizer()
        elif has_gradients:
            self.scaler.update()
        overflow = has_gradients and not skip and not applied
        if applied:
            self.record_optimizer_step(
                skip_scheduler=bool(directive and directive.skip_scheduler_step)
            )
            if integrations.enabled:
                integrations.emit(
                    OptimizerStepCompleted(
                        access=access,
                        identity=StepIdentity(
                            epoch=identity.epoch,
                            batch=identity.batch,
                            global_batch_step=identity.global_batch_step,
                            optimizer_step=self.optimizer_step,
                            accumulation_index=identity.accumulation_index,
                            accumulation_batches=identity.accumulation_batches,
                            rank=identity.rank,
                            world_size=identity.world_size,
                        ),
                    )
                )
        self.zero_grad()
        return StepResult(
            applied=applied,
            overflow=overflow,
            stop_requested=bool(directive is not None and directive.stop_after_step),
        )

    def zero_grad(self) -> None:
        self.optimizer.zero_grad(set_to_none=True)

    def backward(self, loss: Any) -> None:
        self.scaler.scale(loss).backward()

    def apply_optimizer(self) -> bool:
        previous_scale = self.scaler.get_scale()
        self.scaler.step(self.optimizer)
        self.scaler.update()
        return self.scaler.get_scale() >= previous_scale

    def record_optimizer_step(self, *, skip_scheduler: bool = False) -> None:
        for scales in self.prediction_scales:
            scales.project_updated_()
        self.optimizer_step += 1
        if skip_scheduler:
            self.skip_next_scheduler_step = self.scheduler_policy.step_on == "epoch"
        elif self.scheduler_policy.step_on == "optimizer_step":
            self.step_scheduler()

    def step_scheduler(self, metric: float | None = None) -> bool:
        if self.skip_next_scheduler_step:
            self.skip_next_scheduler_step = False
            return False
        # OneCycleLR installs the first rate at construction, at index zero.
        if (
            isinstance(self.scheduler, OneCycleLR)
            and self.scheduler.last_epoch >= self.scheduler.total_steps - 1
        ):
            return False
        if isinstance(self.scheduler, ReduceLROnPlateau):
            if metric is None:
                raise ValueError("ReduceLROnPlateau requires an evaluation metric.")
            self.scheduler.step(metric)
        else:
            self.scheduler.step()
        return True

    def state_dict(
        self, optimizer_state: dict[str, Any] | None = None
    ) -> OptimizationState:
        return OptimizationState(
            optimizer=(
                self.optimizer.state_dict()
                if optimizer_state is None
                else optimizer_state
            ),
            scheduler=self.scheduler.state_dict(),
            scaler=self.scaler.state_dict(),
            optimizer_step=self.optimizer_step,
            skip_next_scheduler_step=self.skip_next_scheduler_step,
        )

    def load_non_optimizer_state(self, state: OptimizationState) -> None:
        self.scheduler.load_state_dict(state.scheduler)
        self.scaler.load_state_dict(state.scaler)
        self.optimizer_step = int(state.optimizer_step)
        self.skip_next_scheduler_step = bool(state.skip_next_scheduler_step)

    def capture_boundary_state(
        self, *, include_groups: bool = False
    ) -> OptimizationBoundaryState:
        # Epoch schedulers can change rates and momentum outside their own
        # state dict. Save those settings only across the epoch transition.
        groups = ()
        if include_groups:
            groups = tuple(
                deepcopy({k: v for k, v in group.items() if k != "params"})
                for group in self.optimizer.param_groups
            )
        return OptimizationBoundaryState(
            scheduler=deepcopy(self.scheduler.state_dict()),
            scaler=deepcopy(self.scaler.state_dict()),
            optimizer_step=self.optimizer_step,
            skip_next_scheduler_step=self.skip_next_scheduler_step,
            optimizer_groups=groups,
        )

    def restore_boundary_state(self, state: OptimizationBoundaryState) -> None:
        if state.optimizer_groups:
            groups = self.optimizer.param_groups
            for group, saved in zip(groups, state.optimizer_groups, strict=True):
                group.update(deepcopy(saved))
        self.scheduler.load_state_dict(deepcopy(state.scheduler))
        self.scaler.load_state_dict(deepcopy(state.scaler))
        self.optimizer_step = state.optimizer_step
        self.skip_next_scheduler_step = state.skip_next_scheduler_step

    def expand_from(self, previous: OptimizationRuntime) -> None:
        """Keep restored state by parameter identity, leaving new parameters fresh."""
        self.optimizer.state.update(previous.optimizer.state)
        old = {g["group_id"]: g for g in previous.optimizer.param_groups}
        groups = self.optimizer.param_groups
        # New semantic groups join the scheduler at its current rate and momentum.
        first = next(iter(old.values()))
        shared = {
            key: first[key]
            for key in ("lr", "momentum", "betas")
            if key in first and all(g.get(key) == first[key] for g in old.values())
        }
        for group in groups:
            group.update(old.get(group["group_id"], shared), params=group["params"])

        boundary = previous.capture_boundary_state()
        if len(groups) != len(old):
            # Semantic grouping can introduce whole groups, including before
            # existing ones. Align per-group scheduler vectors by the same IDs.
            order = {key: i for i, key in enumerate(old)}
            for key, initial in self.scheduler.state_dict().items():
                saved = boundary.scheduler.get(key)
                if (
                    isinstance(initial, list)
                    and len(initial) == len(groups)
                    and isinstance(saved, list)
                    and len(saved) == len(old)
                ):
                    boundary.scheduler[key] = [
                        saved[order[group["group_id"]]]
                        if group["group_id"] in order
                        else value
                        for group, value in zip(groups, initial, strict=True)
                    ]
            if "_last_lr" in boundary.scheduler:
                boundary.scheduler["_last_lr"] = [group["lr"] for group in groups]
        self.restore_boundary_state(boundary)
