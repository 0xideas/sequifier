"""Route catalog parameters into a standard, checkpointable optimizer."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable

import torch
from torch import nn
from torch_optimizer import AdamP

from sequifier.config.optimizer_config import OptimizerPlan
from sequifier.diagnostics import InputError, field_diff
from sequifier.model.parameter_catalog import ParameterCatalog
from sequifier.optimizers.ademamix import AdEMAMix
from sequifier.optimizers.optimizers import get_optimizer_class


@dataclass(frozen=True)
class RoutedOptimizerGroup:
    id: str
    optimizer_name: str
    parameters: tuple[nn.Parameter, ...]
    learning_rate: float
    arguments: dict[str, Any]


def route_optimizer_parameters(
    plan: OptimizerPlan,
    catalog: ParameterCatalog,
    parameters: Iterable[nn.Parameter],
) -> tuple[RoutedOptimizerGroup, ...]:
    """Assign every supplied trainable parameter once, rejecting ambiguous routes."""

    supplied = catalog.parameter_ids(p for p in parameters if p.requires_grad)
    grouped: dict[str, list[nn.Parameter]] = {group.id: [] for group in plan.groups}
    routes = {}
    for group in plan.groups[:-1]:
        assert group.select != "otherwise"
        for key in catalog.matching_ids(group.select, supplied):
            if key in routes:
                raise ValueError(
                    f"Parameter {key!r} matches multiple optimizer groups: {routes[key]!r}, {group.id!r}"
                )
            routes[key] = group.id

    fallback = plan.groups[-1].id
    for descriptor in catalog.descriptors():
        key = descriptor.parameter_id
        if key in supplied:
            grouped[routes.get(key, fallback)].append(catalog.parameter(key))

    empty = [group.id for group in plan.groups if not grouped[group.id]]
    if empty:
        raise ValueError(f"Optimizer groups have no trainable parameters: {empty!r}.")

    return tuple(
        RoutedOptimizerGroup(
            id=group.id,
            optimizer_name=group.optimizer.name,
            parameters=tuple(grouped[group.id]),
            learning_rate=group.learning_rate,
            arguments=dict(group.optimizer.arguments),
        )
        for group in plan.groups
    )


class CompositeOptimizer(torch.optim.Optimizer):
    """Expose several disjoint optimizers as one ordinary PyTorch optimizer.

    Child groups and state are shared with this facade. This lets schedulers,
    gradient scaling, integrations, and PyTorch state-dict helpers operate on
    one optimizer with the usual ``state`` and ``param_groups`` layout.
    """

    def __init__(self, groups: tuple[RoutedOptimizerGroup, ...]):
        if not groups:
            raise ValueError("A composite optimizer requires at least one group.")
        super().__init__([{"params": group.parameters} for group in groups], {})
        children: list[torch.optim.Optimizer] = []
        exposed_groups: list[dict[str, Any]] = []
        for group in groups:
            optimizer_class = get_optimizer_class(group.optimizer_name)
            child = optimizer_class(
                [{"params": group.parameters, "group_id": group.id}],
                lr=group.learning_rate,
                **group.arguments,
            )
            self.state.update(child.state)
            child.state = self.state
            children.append(child)
            exposed_groups.append(child.param_groups[0])
        self._children = children
        self.param_groups = exposed_groups

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for child in self._children:
            child.step()
        return loss

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        saved_ids = [
            group.get("group_id") for group in state_dict.get("param_groups", ())
        ]
        current_ids = [group["group_id"] for group in self.param_groups]
        if saved_ids != current_ids:
            raise InputError(
                "Checkpoint optimizer groups do not match the current plan: "
                f"{field_diff(current_ids, saved_ids)}"
            )
        super().load_state_dict(state_dict)
        for child, group in zip(self._children, self.param_groups):
            child.param_groups = [group]
            child.state = self.state


# These optimizers add epsilon in parameter precision unless the step is
# fused. Match implementations, since third-party optimizers can share names
# with PyTorch optimizers while using FP32 internally.
_PARAMETER_PRECISION_EPS = (
    torch.optim.Adadelta,
    torch.optim.Adagrad,
    torch.optim.Adam,
    torch.optim.AdamW,
    torch.optim.Adamax,
    torch.optim.NAdam,
    torch.optim.RAdam,
    torch.optim.RMSprop,
    AdamP,
    AdEMAMix,
)


def validate_optimizer_precision(
    optimizer: torch.optim.Optimizer,
    trainable: set[nn.Parameter] | None = None,
) -> None:
    """Prevent zero-gradient FP16 rows from receiving a 0/0 update."""
    children = (
        optimizer._children
        if isinstance(optimizer, CompositeOptimizer)
        else (optimizer,)
    )
    for child in children:
        if not isinstance(child, _PARAMETER_PRECISION_EPS):
            continue
        for group in child.param_groups:
            if not any(
                p.dtype == torch.float16
                and p.requires_grad
                and (trainable is None or p in trainable)
                for p in group["params"]
            ):
                continue
            dtype = torch.float32 if group.get("fused") else torch.float16
            eps = torch.tensor(group["eps"], dtype=dtype, device="cpu").item()
            if isinstance(child, torch.optim.Adagrad) and eps == 0:
                # Adagrad's accumulator never decreases. A positive starting
                # value in parameter precision already prevents a zero divisor.
                initial = torch.tensor(
                    group["initial_accumulator_value"],
                    dtype=torch.float16,
                    device="cpu",
                ).item()
                if math.isfinite(initial) and initial > 0:
                    continue
            if not math.isfinite(eps) or eps <= 0:
                name = type(child).__name__
                if "group_id" in group:
                    name += f" group {group['group_id']!r}"
                raise ValueError(
                    f"{name} with trainable float16 parameters requires a finite, "
                    f"positive eps in {dtype}. Got eps={group['eps']!r}. "
                    "Set optimizer.arguments.eps to a representable value "
                    "(for example 1e-4) or use higher-precision parameters."
                )
