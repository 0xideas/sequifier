"""Explicit capabilities for local PPO/GRPO environments and seeded rollout bridges."""

import json
from dataclasses import dataclass, field
from typing import Any, Literal, Mapping, Protocol

import numpy as np

from sequifier.contract_versions import (
    ONLINE_POLICY_PROTOCOL,
    ContractVersions,
    require_contract_version,
)
from sequifier.diagnostics import InputError, mapping_diff
from sequifier.integration.factories import load_factory
from sequifier.io.values import (
    DomainValue,
    numeric_scalar,
    portable_fields,
    portable_value,
)


@dataclass(frozen=True)
class OnlineResetResult:
    observation: Mapping[str, Any]
    static_inputs: Mapping[str, Any] = field(default_factory=dict)
    units: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class OnlineStepResult:
    observation: Mapping[str, Any]
    reward: float
    terminated: bool = False
    truncated: bool = False
    units: Mapping[str, str] = field(default_factory=dict)
    success: bool | None = None


@dataclass(frozen=True)
class EnvironmentCapabilities:
    seeded_reset: bool = False
    exact_snapshot: bool = False
    group_start: Literal["snapshot", "scenario"] | None = None
    reproducible_group_start: bool = False
    # captured: the start token fixes simulator RNG state; reset_group must still
    # use its rollout seed for independent future environment randomness.
    group_start_randomness: Literal["captured", "independent"] = "independent"

    def __post_init__(self):
        if any(
            (not isinstance(flag, bool))
            for flag in (
                self.seeded_reset,
                self.exact_snapshot,
                self.reproducible_group_start,
            )
        ):
            raise ValueError("environment capability flags must be booleans")
        if self.group_start not in {
            None,
            "snapshot",
            "scenario",
        } or self.group_start_randomness not in {"captured", "independent"}:
            raise ValueError("unsupported group-start capability")
        if self.reproducible_group_start and self.group_start is None:
            raise ValueError(
                "reproducible_group_start requires a declared group_start capability"
            )


class OnlineEnvironmentAdapterBase:
    """Supply the protocol metadata for an online policy adapter."""

    protocol = ONLINE_POLICY_PROTOCOL
    protocol_version = ContractVersions.ONLINE_POLICY_ADAPTER


class OnlineEnvironmentAdapter(Protocol):
    protocol: str
    protocol_version: int
    implementation_id: str
    capabilities: EnvironmentCapabilities

    def reset(self, seed: int) -> OnlineResetResult: ...
    def reset_from_observation(
        self, initial: OnlineResetResult, seed: int
    ) -> OnlineResetResult: ...
    def step(self, action: Mapping[str, DomainValue]) -> OnlineStepResult: ...
    def close(self) -> None: ...
    def snapshot_state(self) -> dict: ...
    def restore_state(self, state: dict) -> None: ...
    def create_group_start(self, seed: int) -> object: ...
    def reset_group(self, token: object, rollout_seed: int) -> OnlineResetResult: ...


def load_online_adapter(spec):
    adapter = load_factory(spec.factory)(**spec.config)
    try:
        validate_online_adapter(adapter)
        return adapter
    except BaseException:
        try:
            close = adapter.close
        except AttributeError:
            close = None
        if callable(close):
            close()
        raise


def validate_online_adapter(adapter):
    try:
        protocol = adapter.protocol
    except AttributeError:
        protocol = None
    if protocol != ONLINE_POLICY_PROTOCOL:
        raise ValueError(f"adapter.protocol must be {ONLINE_POLICY_PROTOCOL!r}")
    try:
        protocol_version = adapter.protocol_version
    except AttributeError:
        protocol_version = None
    require_contract_version(
        "online policy environment adapter protocol",
        protocol_version,
        ContractVersions.ONLINE_POLICY_ADAPTER,
    )
    try:
        implementation_id = adapter.implementation_id
    except AttributeError:
        implementation_id = None
    if not isinstance(implementation_id, str) or not implementation_id.strip():
        raise ValueError("online adapter requires a nonempty implementation_id")
    try:
        capabilities = adapter.capabilities
    except AttributeError:
        capabilities = None
    if not isinstance(capabilities, EnvironmentCapabilities):
        raise ValueError("online adapter requires explicit EnvironmentCapabilities")
    try:
        methods = (adapter.reset, adapter.step, adapter.close)
    except AttributeError as error:
        raise ValueError(f"online adapter requires {error.name}") from error
    for name, method in zip(("reset", "step", "close"), methods):
        if not callable(method):
            raise ValueError(f"online adapter requires {name}")


def require_exact_snapshot(adapter):
    if adapter.capabilities.exact_snapshot is not True:
        raise ValueError("exact PPO resume requires capabilities.exact_snapshot")
    try:
        methods = (adapter.snapshot_state, adapter.restore_state)
    except AttributeError as error:
        raise ValueError(f"exact snapshot adapter requires {error.name}") from error
    for name, method in zip(("snapshot_state", "restore_state"), methods):
        if not callable(method):
            raise ValueError(f"exact snapshot adapter requires {name}")


def require_group_start(adapter, *, exact=False):
    if adapter.capabilities.group_start not in {"snapshot", "scenario"}:
        raise ValueError(
            "GRPO requires explicit group_start: snapshot or scenario capability; a repeated seed is insufficient"
        )
    try:
        methods = (adapter.create_group_start, adapter.reset_group)
    except AttributeError as error:
        raise ValueError(f"group-start adapter requires {error.name}") from error
    for name, method in zip(("create_group_start", "reset_group"), methods):
        if not callable(method):
            raise ValueError(f"group-start adapter requires {name}")
    if exact and adapter.capabilities.reproducible_group_start is not True:
        raise ValueError(
            "exact GRPO resume requires documented reproducible_group_start capability"
        )


def validate_start_token(token):
    try:
        # Tokens are opaque to Sequifier, but must survive portable JSON round trips.
        encoded = json.dumps(token, allow_nan=False, sort_keys=True)
        decoded = json.loads(encoded)
        if decoded != token:
            raise ValueError("group-start token changes after JSON serialization")
        return decoded
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "group-start token must be finite JSON-serializable content"
        ) from exc


def _observation_fields(values, compact_images):
    if not compact_images:
        return portable_fields(values)
    return {
        key: (
            value.copy()
            if isinstance(value, np.ndarray)
            and (
                (key.startswith("__image:") and value.dtype == np.uint8)
                or (key.startswith("__image_mask:") and value.dtype == np.bool_)
            )
            else portable_value(value)
        )
        for key, value in values.items()
    }


def validate_reset(result, units, *, compact_images=False):
    if not isinstance(result, OnlineResetResult):
        raise InputError(
            f"Online reset requires OnlineResetResult, found {type(result).__name__}"
        )
    if dict(result.units) != units:
        raise InputError(
            f"Online reset units differ: {mapping_diff(units, result.units)}"
        )
    return OnlineResetResult(
        _observation_fields(result.observation, compact_images),
        portable_fields(result.static_inputs),
        dict(result.units),
    )


def validate_step(result, units, *, compact_images=False):
    if not isinstance(result, OnlineStepResult):
        raise ValueError(
            "online step must return OnlineStepResult with an immediate scalar reward"
        )
    if not isinstance(result.terminated, bool) or not isinstance(
        result.truncated, bool
    ):
        raise ValueError("online boundary flags must be booleans")
    if dict(result.units) != units:
        raise InputError(
            f"Online observation units changed: {mapping_diff(units, result.units)}"
        )
    numeric_scalar(result.reward, "online reward")
    if result.observation is None:
        raise ValueError(
            "Every step requires its genuine successor observation, including termination"
        )
    if result.success is not None and not isinstance(result.success, bool):
        raise ValueError("adapter success must be boolean when defined")
    return OnlineStepResult(
        _observation_fields(result.observation, compact_images),
        float(result.reward),
        result.terminated,
        result.truncated,
        dict(result.units),
        result.success,
    )


def require_seeded_reset(adapter):
    try:
        reset = adapter.reset_from_observation
    except AttributeError:
        reset = None
    if not adapter.capabilities.seeded_reset or not callable(reset):
        raise ValueError(
            "policy rollout requires seeded_reset and reset_from_observation(initial, seed)"
        )


def adapter_identity(adapter, expected=None):
    from dataclasses import asdict

    identity = {
        "module": type(adapter).__module__,
        "class": type(adapter).__qualname__,
        "protocol": adapter.protocol,
        "protocol_version": adapter.protocol_version,
        "implementation_id": adapter.implementation_id,
        "capabilities": asdict(adapter.capabilities),
    }
    if expected is not None and identity != expected:
        from sequifier.planning.artifacts import setting_difference

        diff = setting_difference(expected, identity, "adapter")
        raise InputError(
            f"Environment adapter identity changed since preflight: {diff}"
        )
    return identity
