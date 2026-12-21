"""Centralized, configurable trainable-parameter initialization."""

import math
import warnings
from collections import Counter
from collections.abc import Iterable, Sequence

import torch
from torch import Tensor, nn

from sequifier.config.initialization_config import (
    IdentityPlusNormalInitialization,
    InitializationMethodConfig,
    InitializationTarget,
    ModelInitializationConfig,
    NormalInitialization,
    OnesInitialization,
    XavierUniformInitialization,
    ZerosInitialization,
)
from sequifier.diagnostics import InputError, brief
from sequifier.model.images import ImageEncoder
from sequifier.model.ingestions import BaseFeatureIngestion
from sequifier.model.initialization_seed import isolated_initialization
from sequifier.model.parameter_groups import (
    ParameterAssignments,
    ParameterBatch,
    semantic_batches,
)
from sequifier.typechecking import beartype

_DEFAULT_METHODS: dict[str, InitializationMethodConfig] = {
    "normal": NormalInitialization(method="normal", std=0.02),
    "ones": OnesInitialization(method="ones"),
    "zeros": ZerosInitialization(method="zeros"),
    "identity_plus_normal": IdentityPlusNormalInitialization(
        method="identity_plus_normal", std=0.02
    ),
    "xavier_uniform": XavierUniformInitialization(method="xavier_uniform", gain=1.0),
}


@beartype
def _fan_in(weight: Tensor) -> int:
    if weight.ndim < 2:
        raise ValueError(
            f"Fan-in initialization requires at least two dimensions, got {weight.shape}."
        )
    return weight.shape[1] * math.prod(weight.shape[2:])


@beartype
def _fan_out(weight: Tensor) -> int:
    if weight.ndim < 2:
        raise ValueError(
            f"Fan-out initialization requires at least two dimensions, got {weight.shape}."
        )
    return weight.shape[0] * math.prod(weight.shape[2:])


class _ModelWeightInitializer:
    """Apply current defaults with optional semantic layer-group overrides."""

    @beartype
    def __init__(self, model: nn.Module):
        self.methods = ParameterAssignments[InitializationMethodConfig](
            model, "initialization"
        )
        self.seeds = ParameterAssignments[int](model, "initialization seed")
        self.scopes: list[
            tuple[int | None, list[tuple[ParameterBatch, list[Tensor]]]]
        ] = []
        self.padding_rows: set[tuple[Tensor, int]] = set()
        # A fine-tuned image backbone has trainable but already initialized weights.
        self.initialized = {p for p in model.parameters() if not p.requires_grad}
        for module in model.modules():
            if isinstance(module, ImageEncoder) and module.pretrained:
                self.initialized.update(module.backbone.parameters())
        self.matched_override_targets: set[InitializationTarget] = set()

    def collect(self, model, initialization, *, seed=None, excluded=()):
        """Gather requests before a default or an earlier branch can claim a weight."""
        batches = []
        targets = set()
        owned = set(model.parameters()).difference(self.initialized, excluded)
        for batch in semantic_batches(model):
            target = batch.group, batch.kind
            if any(p is not None for p in batch.parameters):
                targets.add(target)
            pending = [p for p in batch.parameters if p in owned]
            if not pending:
                continue
            batches.append((batch, pending))
            if batch.padding_idx is not None:
                self.padding_rows.add((pending[0], batch.padding_idx))
            method = getattr(initialization.override_for(batch.group), batch.kind, None)
            source = f"{batch.group}.{batch.kind}"
            self.seeds.assign(pending, source, seed)
            self.methods.assign(pending, source, method)
            if method is not None:
                self.matched_override_targets.add(target)
        self.scopes.append((seed, batches))
        return targets

    def _pending_groups(self, parameters, seed):
        # Compare methods directly. A joint batch has at most three projections.
        groups = []
        for parameter in parameters:
            if parameter in self.initialized or self.seeds.get(parameter) != seed:
                continue
            self.initialized.add(parameter)
            method = self.methods.get(parameter)
            for existing, group in groups:
                if method == existing:
                    group.append(parameter)
                    break
            else:
                groups.append((method, [parameter]))
        return groups

    @torch.no_grad()
    def initialize(self) -> None:
        for seed, batches in self.scopes:
            with isolated_initialization(seed):
                for batch, parameters in batches:
                    for method, pending in self._pending_groups(parameters, seed):
                        self._apply_method(batch, pending, method)
        for parameter, index in self.padding_rows:
            parameter[index].zero_()

    @beartype
    def _apply_method(
        self,
        batch: ParameterBatch,
        tensors: Sequence[Tensor],
        config: InitializationMethodConfig | None,
    ) -> None:
        if config is None:
            if batch.default == "joint_xavier":
                fan_out = sum(_fan_out(p) for p in batch.parameters if p is not None)
                self._joint_xavier_uniform_raw(tensors, fan_out=fan_out)
                return
            if batch.default == "attention_bias":
                for parameter in tensors:
                    if parameter is batch.parameters[0]:
                        nn.init.zeros_(parameter)
                    else:
                        nn.init.xavier_normal_(parameter)
                return
            config = _DEFAULT_METHODS[batch.default]
        if config.method == "preserve":
            return

        for parameter in tensors:
            if not parameter.is_floating_point():
                raise TypeError(
                    f"Initialization for {batch.group}.{batch.kind} requires a "
                    f"floating-point tensor, got {parameter.dtype}."
                )

        try:
            if config.method == "normal":
                for parameter in tensors:
                    nn.init.normal_(parameter, mean=config.mean, std=config.std)
            elif config.method == "uniform":
                for parameter in tensors:
                    nn.init.uniform_(parameter, a=config.low, b=config.high)
            elif config.method == "xavier_uniform":
                if config.fan_mode == "joint":
                    self._joint_xavier_uniform_raw(tensors, gain=config.gain)
                else:
                    for parameter in tensors:
                        nn.init.xavier_uniform_(parameter, gain=config.gain)
            elif config.method == "xavier_normal":
                if config.fan_mode == "joint":
                    self._joint_xavier_normal_raw(tensors, gain=config.gain)
                else:
                    for parameter in tensors:
                        nn.init.xavier_normal_(parameter, gain=config.gain)
            elif config.method == "kaiming_uniform":
                for parameter in tensors:
                    nn.init.kaiming_uniform_(
                        parameter,
                        a=config.a,
                        mode=config.mode,
                        nonlinearity=config.nonlinearity,
                    )
            elif config.method == "kaiming_normal":
                for parameter in tensors:
                    nn.init.kaiming_normal_(
                        parameter,
                        a=config.a,
                        mode=config.mode,
                        nonlinearity=config.nonlinearity,
                    )
            elif config.method == "constant":
                for parameter in tensors:
                    nn.init.constant_(parameter, config.value)
            elif config.method == "zeros":
                for parameter in tensors:
                    nn.init.zeros_(parameter)
            elif config.method == "ones":
                for parameter in tensors:
                    nn.init.ones_(parameter)
            elif config.method == "identity_plus_normal":
                for parameter in tensors:
                    self._identity_plus_normal_raw(
                        parameter,
                        mean=config.mean,
                        std=config.std,
                    )
            else:
                raise ValueError(f"Unknown initialization method: {config.method}")
        except (RuntimeError, ValueError) as error:
            shapes = Counter(tuple(parameter.shape) for parameter in tensors)
            summary = brief(f"{shape} x{count}" for shape, count in shapes.items())
            raise InputError(
                f"Cannot apply {config.method!r} to {batch.group}.{batch.kind} "
                f"with tensor shapes {summary}: {error}"
            ) from error

    @staticmethod
    @beartype
    def _joint_xavier_uniform_raw(
        parameters: Iterable[Tensor],
        *,
        gain: float = 1.0,
        fan_out: int | None = None,
    ) -> None:
        weights = list(parameters)
        joint_fan_out = (
            sum(_fan_out(weight) for weight in weights) if fan_out is None else fan_out
        )
        for weight in weights:
            bound = gain * math.sqrt(6.0 / (_fan_in(weight) + joint_fan_out))
            nn.init.uniform_(weight, -bound, bound)

    @staticmethod
    @beartype
    def _joint_xavier_normal_raw(
        parameters: Iterable[Tensor],
        *,
        gain: float = 1.0,
    ) -> None:
        weights = list(parameters)
        joint_fan_out = sum(_fan_out(weight) for weight in weights)
        for weight in weights:
            std = gain * math.sqrt(2.0 / (_fan_in(weight) + joint_fan_out))
            nn.init.normal_(weight, mean=0.0, std=std)

    @staticmethod
    @beartype
    def _identity_plus_normal_raw(
        parameter: Tensor,
        *,
        mean: float,
        std: float,
    ) -> None:
        if parameter.ndim != 2 or parameter.shape[1] != parameter.shape[0] + 1:
            raise ValueError(
                "identity_plus_normal requires a matrix with one more input "
                f"than output feature, got {tuple(parameter.shape)}"
            )
        with torch.no_grad():
            parameter.zero_()
            parameter[:, :-1].copy_(
                torch.eye(
                    parameter.shape[0],
                    device=parameter.device,
                    dtype=parameter.dtype,
                )
            )
            parameter[:, -1].normal_(mean=mean, std=std)


@beartype
def initialize_model_weights(
    model: nn.Module,
    initialization: ModelInitializationConfig | None = None,
    *,
    warn_unmatched: bool = True,
) -> set[InitializationTarget]:
    """Initialize parameters and return the configured targets that matched."""

    initialization = initialization or ModelInitializationConfig()
    initializer = _ModelWeightInitializer(model)
    initializer.collect(model, initialization)
    initializer.initialize()
    unmatched = initialization.configured_targets().difference(
        initializer.matched_override_targets
    )
    if warn_unmatched and unmatched:
        targets = ", ".join(f"{group}.{kind}" for group, kind in sorted(unmatched))
        warnings.warn(
            f"Initialization overrides matched no parameters: {targets}",
            stacklevel=2,
        )
    return initializer.matched_override_targets


def initialize_owned_ingestion(
    model: BaseFeatureIngestion, initialization, *, warn_unmatched=True
):
    def active(node):
        if node.initialization_seed is not None:
            return True
        # A single unwrapped group can override the interface's initialization.
        config = node.initialization_config
        if (
            config is not None
            and (node is not model or config.initialization != initialization)
            and config.initialization.configured_targets()
        ):
            return True
        return any(active(child) for child in node.initialization_children())

    if not active(model):
        return initialize_model_weights(
            model, initialization, warn_unmatched=warn_unmatched
        )
    initializer = _ModelWeightInitializer(model)

    def visit(node, inherited):
        config = node.initialization_config
        values = inherited.model_dump(mode="python", exclude_none=True)
        if config is not None:
            for group, targets in config.initialization.model_dump(
                mode="python", exclude_none=True
            ).items():
                values[group] = {**values.get(group, {}), **targets}
        effective = ModelInitializationConfig.model_validate(values)
        branches = tuple(node.initialization_children())
        excluded = {p for child in branches for p in child.parameters()}
        targets = initializer.collect(
            node, effective, seed=node.initialization_seed, excluded=excluded
        )
        if config is not None:
            unmatched = config.initialization.configured_targets() - targets
            if unmatched:
                warnings.warn(
                    f"Initialization overrides matched no parameters in ingestion scope {config.type!r}: {sorted(unmatched)}",
                    stacklevel=2,
                )
        for child in branches:
            visit(child, effective)

    visit(model, initialization)
    initializer.initialize()
    return initializer.matched_override_targets
