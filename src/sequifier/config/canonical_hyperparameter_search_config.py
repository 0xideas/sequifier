"""Hyperparameter sampling over canonical authored training configs.

The canonical training schema contains user-named interfaces, datasets, parts,
and phases.  A second hand-maintained mirror of that schema would inevitably
exclude valid training configurations, so this module samples a recursive
override tree and validates every materialized trial with ``SequifierConfig``.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import warnings
from dataclasses import dataclass
from decimal import Decimal
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from pydantic import ConfigDict, Field, PrivateAttr, ValidationError, model_validator

from sequifier.config.composition import (
    ComponentPath,
    changes_component_variant,
    component_discriminator,
    load_composed_yaml_config,
    merge_component_patch,
)
from sequifier.config.naming import ConfigModel, RunSeed, StudyName
from sequifier.config.train_config import SequifierConfig, load_train_config_with_source
from sequifier.config.training_resolution import (
    _view_members,
    dataset_interface_name,
    initialization_model_config,
    phase_interface,
    preference_manifest_paths,
    resolve_execution_settings,
)
from sequifier.diagnostics import InputError, brief, validation_message
from sequifier.planning.artifacts import ProjectFiles, setting_difference
from sequifier.trajectory.preferences import load_preferences
from sequifier.typechecking import beartype

_MISSING = object()
_DISTRIBUTION_KEYS = frozenset({"low", "high", "step", "log", "type"})
_PRIMITIVE_CATEGORICAL_TYPES = (str, int, float, bool, type(None))


@beartype
def _path_name(path: ComponentPath) -> str:
    """Return a stable, readable Optuna parameter name."""

    value = ""
    for component in path:
        if isinstance(component, int):
            value += f"[{component}]"
        else:
            value += ("." if value else "") + component
    return value or "config"


@beartype
def _candidate_identity(value: Any) -> str:
    try:
        return json.dumps(
            value,
            allow_nan=False,
            default=str,
            separators=(",", ":"),
            sort_keys=True,
        )
    except (TypeError, ValueError):
        return repr(value)


@dataclass(frozen=True)
class _SearchSpace:
    path: ComponentPath
    kind: Literal["categorical", "int", "float"]
    choices: tuple[Any, ...] = ()
    low: int | float | None = None
    high: int | float | None = None
    step: int | float | None = None
    log: bool = False

    @property
    @beartype
    def name(self) -> str:
        return _path_name(self.path)

    @beartype
    def baseline(self) -> Any:
        if self.kind == "categorical":
            return copy.deepcopy(self.choices[0])
        return self.low

    @beartype
    def sample(self, trial: Any) -> Any:
        if self.kind == "int":
            assert isinstance(self.low, int) and isinstance(self.high, int)
            assert isinstance(self.step, int)
            return trial.suggest_int(
                self.name,
                self.low,
                self.high,
                step=self.step,
                log=self.log,
            )
        if self.kind == "float":
            assert self.low is not None and self.high is not None
            return trial.suggest_float(
                self.name,
                float(self.low),
                float(self.high),
                step=None if self.step is None else float(self.step),
                log=self.log,
            )

        if all(
            isinstance(value, _PRIMITIVE_CATEGORICAL_TYPES) for value in self.choices
        ):
            selected = trial.suggest_categorical(self.name, list(self.choices))
            return copy.deepcopy(selected)
        index = trial.suggest_categorical(
            f"{self.name}.__choice_index",
            list(range(len(self.choices))),
        )
        return copy.deepcopy(self.choices[index])

    @beartype
    def grid_size(self) -> int:
        if self.kind == "categorical":
            return len(self.choices)
        if self.kind == "int":
            assert isinstance(self.low, int) and isinstance(self.high, int)
            assert isinstance(self.step, int)
            return (self.high - self.low) // self.step + 1
        if self.step is None:
            raise ValueError(
                f"{self.name}.step must be configured for grid search because "
                "an unstepped float distribution has infinitely many combinations."
            )
        assert self.low is not None and self.high is not None
        low = Decimal(str(self.low))
        high = Decimal(str(self.high))
        step = Decimal(str(self.step))
        return int((high - low) // step) + 1

    @beartype
    def validation_parameters(self) -> list[tuple[str, Any]]:
        """Return trial parameters covering categorical values or range extrema."""

        if self.kind == "categorical":
            if all(
                isinstance(value, _PRIMITIVE_CATEGORICAL_TYPES)
                for value in self.choices
            ):
                return [(self.name, value) for value in self.choices]
            return [
                (f"{self.name}.__choice_index", index)
                for index in range(len(self.choices))
            ]
        if self.kind == "int":
            assert isinstance(self.low, int) and isinstance(self.high, int)
            assert isinstance(self.step, int)
            sampled_high = self.low + ((self.high - self.low) // self.step) * self.step
            values = [self.low]
            if sampled_high != self.low:
                values.append(sampled_high)
            return [(self.name, value) for value in values]

        assert self.low is not None and self.high is not None
        sampled_high = float(self.high)
        if self.step is not None:
            low = Decimal(str(self.low))
            high = Decimal(str(self.high))
            step = Decimal(str(self.step))
            sampled_high = float(low + ((high - low) // step) * step)
        values = [float(self.low)]
        if sampled_high != float(self.low):
            values.append(sampled_high)
        return [(self.name, value) for value in values]


class _ValidationTrial:
    """Minimal Optuna-trial interface used for eager candidate validation."""

    @beartype
    def __init__(self, params: dict[str, Any]):
        self.params = params

    @beartype
    def suggest_categorical(self, name: str, choices: list[Any]) -> Any:
        return self.params.get(name, choices[0])

    @beartype
    def suggest_int(
        self,
        name: str,
        low: int,
        high: int,
        *,
        step: int = 1,
        log: bool = False,
    ) -> int:
        return self.params.get(name, low)

    @beartype
    def suggest_float(
        self,
        name: str,
        low: float,
        high: float,
        *,
        step: float | None = None,
        log: bool = False,
    ) -> float:
        return self.params.get(name, low)


class _CompiledValue:
    @beartype
    def materialize(self, trial: Any | None) -> Any:
        raise NotImplementedError

    def materialize_against(self, current: Any, trial: Any | None) -> Any:
        return self.materialize(trial)

    @beartype
    def spaces(self) -> list[_SearchSpace]:
        return []


@dataclass(frozen=True)
class _LiteralValue(_CompiledValue):
    value: Any

    @beartype
    def materialize(self, trial: Any | None) -> Any:
        return copy.deepcopy(self.value)


@dataclass(frozen=True)
class _SampledValue(_CompiledValue):
    space: _SearchSpace

    @beartype
    def materialize(self, trial: Any | None) -> Any:
        return self.space.baseline() if trial is None else self.space.sample(trial)

    @beartype
    def spaces(self) -> list[_SearchSpace]:
        return [self.space]


@dataclass(frozen=True)
class _MappingValue(_CompiledValue):
    path: ComponentPath
    base: dict[str, Any]
    children: dict[str, _CompiledValue]
    variants: _SampledValue | None = None

    @beartype
    def materialize(self, trial: Any | None) -> dict[str, Any]:
        return self.materialize_against(self.base, trial)

    @beartype
    def materialize_against(
        self,
        current: Any,
        trial: Any | None,
    ) -> dict[str, Any]:
        base = current if isinstance(current, dict) else {}
        result = (
            merge_component_patch(base, self.variants.materialize(trial), self.path)
            if self.variants
            else copy.deepcopy(base)
        )
        discriminator = component_discriminator(self.path)
        selectors: dict[str, Any] = dict(self.children)
        if discriminator is not None and discriminator in self.children:
            selectors[discriminator] = self.children[discriminator].materialize(trial)
        if changes_component_variant(result, selectors, self.path):
            result = {}
        for key, child in self.children.items():
            result[key] = (
                selectors[key]
                if key == discriminator
                else child.materialize_against(result.get(key, _MISSING), trial)
            )
        return result

    @beartype
    def spaces(self) -> list[_SearchSpace]:
        spaces = self.variants.spaces() if self.variants else []
        return spaces + [
            space for child in self.children.values() for space in child.spaces()
        ]


@dataclass(frozen=True)
class _ListValue(_CompiledValue):
    path: ComponentPath
    base: list[Any]
    children: dict[int, _CompiledValue]

    @beartype
    def materialize(self, trial: Any | None) -> list[Any]:
        return self.materialize_against(self.base, trial)

    @beartype
    def materialize_against(self, current: Any, trial: Any | None) -> list[Any]:
        if not isinstance(current, list):
            raise ValueError(
                f"{_path_name(self.path)} indexed parameters require a list in "
                "the selected variant"
            )
        result = copy.deepcopy(current)
        for index, child in self.children.items():
            if index >= len(result):
                raise ValueError(
                    f"{_path_name(self.path)} index {index} is outside the "
                    f"selected variant list of length {len(result)}"
                )
            result[index] = child.materialize_against(result[index], trial)
        return result

    @beartype
    def spaces(self) -> list[_SearchSpace]:
        return [space for child in self.children.values() for space in child.spaces()]


@beartype
def _categorical_space(path: ComponentPath, choices: Any) -> _SampledValue:
    if not isinstance(choices, list) or not choices:
        raise ValueError(f"{_path_name(path)} choices must be a non-empty list")
    identities = [_candidate_identity(value) for value in choices]
    if len(identities) != len(set(identities)):
        raise ValueError(f"{_path_name(path)} choices cannot contain duplicates")
    return _SampledValue(
        _SearchSpace(path=path, kind="categorical", choices=tuple(choices))
    )


@beartype
def _distribution_space(
    path: ComponentPath,
    expression: dict[str, Any],
    base: Any,
) -> _SampledValue:
    low = expression["low"]
    high = expression["high"]
    step = expression.get("step")
    log = expression.get("log", False)
    explicit_type = expression.get("type")

    if isinstance(low, bool) or isinstance(high, bool):
        raise ValueError(f"{_path_name(path)} distribution bounds must be numeric")
    if not isinstance(low, (int, float)) or not isinstance(high, (int, float)):
        raise ValueError(f"{_path_name(path)} distribution bounds must be numeric")
    if low > high:
        raise ValueError(
            f"{_path_name(path)} distribution low must be <= high, got {low} > {high}"
        )
    if explicit_type not in {None, "int", "float"}:
        raise ValueError(
            f"{_path_name(path)} distribution type must be 'int' or 'float'"
        )
    if not isinstance(log, bool):
        raise ValueError(f"{_path_name(path)} distribution log must be a boolean")
    if log and low <= 0:
        raise ValueError(f"{_path_name(path)} log distributions require low > 0")

    is_int = explicit_type == "int" or (
        explicit_type is None
        and isinstance(base, int)
        and not isinstance(base, bool)
        and isinstance(low, int)
        and isinstance(high, int)
    )
    if explicit_type is None and (base is _MISSING or base is None):
        is_int = isinstance(low, int) and isinstance(high, int)

    if is_int:
        if not isinstance(low, int) or not isinstance(high, int):
            raise ValueError(
                f"{_path_name(path)} integer distribution requires integer bounds"
            )
        if step is None:
            step = 1
        if not isinstance(step, int) or isinstance(step, bool) or step <= 0:
            raise ValueError(
                f"{_path_name(path)} integer distribution step must be a "
                "positive integer"
            )
        if log and step != 1:
            raise ValueError(
                f"{_path_name(path)} log integer distributions require step=1"
            )
        return _SampledValue(
            _SearchSpace(
                path=path,
                kind="int",
                low=low,
                high=high,
                step=step,
                log=log,
            )
        )

    if step is not None and (
        not isinstance(step, (int, float)) or isinstance(step, bool) or step <= 0
    ):
        raise ValueError(f"{_path_name(path)} float distribution step must be positive")
    if log and step is not None:
        raise ValueError(
            f"{_path_name(path)} log float distributions cannot configure step"
        )
    return _SampledValue(
        _SearchSpace(
            path=path,
            kind="float",
            low=float(low),
            high=float(high),
            step=None if step is None else float(step),
            log=log,
        )
    )


@beartype
def _is_distribution(expression: dict[Any, Any]) -> bool:
    keys = set(expression)
    return {"low", "high"} <= keys and keys <= _DISTRIBUTION_KEYS


@beartype
def _list_index_mapping(expression: dict[Any, Any]) -> dict[int, Any] | None:
    if not expression:
        return {}
    converted: dict[int, Any] = {}
    for raw_index, value in expression.items():
        if isinstance(raw_index, int):
            index = raw_index
        elif isinstance(raw_index, str) and raw_index.isdigit():
            index = int(raw_index)
        else:
            return None
        converted[index] = value
    return converted


@beartype
def _compile_value(expression: Any, base: Any, path: ComponentPath) -> _CompiledValue:
    if isinstance(expression, dict):
        if set(expression) == {"$choices"}:
            return _categorical_space(path, expression["$choices"])
        if set(expression) == {"$fixed"}:
            if not isinstance(expression["$fixed"], (dict, list)):
                raise ValueError(f"{_path_name(path)}: use primitive scalars directly")
            return _LiteralValue(expression["$fixed"])
        if set(expression) == {"$range"}:
            spec = expression["$range"]
            if not isinstance(spec, dict) or not _is_distribution(spec):
                raise ValueError(
                    f"{_path_name(path)}.$range requires low, high and optional step/log/type"
                )
            return _distribution_space(path, spec, base)
        if _is_distribution(expression) and not isinstance(base, dict):
            raise ValueError(
                f"{_path_name(path)}: wrap numeric distributions in $range"
            )
        unsupported = {
            key for key in expression if isinstance(key, str) and key.startswith("$")
        } - {"$variants"}
        if unsupported:
            raise InputError(
                f"{_path_name(path)}: invalid search operator combination {brief(sorted(unsupported))}"
            )

    if isinstance(base, list) and isinstance(expression, dict):
        indexed = _list_index_mapping(expression)
        if indexed is not None:
            children: dict[int, _CompiledValue] = {}
            for index, child_expression in indexed.items():
                if index < 0 or index >= len(base):
                    raise ValueError(
                        f"{_path_name(path)} index {index} is outside the base list"
                    )
                children[index] = _compile_value(
                    child_expression,
                    base[index],
                    (*path, index),
                )
            return _ListValue(path, copy.deepcopy(base), children)

    if isinstance(expression, dict):
        base_mapping = copy.deepcopy(base) if isinstance(base, dict) else {}
        if isinstance(base, dict) and changes_component_variant(base, expression, path):
            base_mapping = {}
        variant_key = "$variants" if "$variants" in expression else None
        child_expressions = {
            key: value for key, value in expression.items() if key != variant_key
        }
        mapping_children = {
            str(key): _compile_value(
                child_expression,
                base_mapping.get(str(key), _MISSING),
                (*path, str(key)),
            )
            for key, child_expression in child_expressions.items()
        }
        if variant_key is not None:
            if not isinstance(base, dict):
                raise ValueError(
                    f"{_path_name(path)} variants require a mapping-valued base"
                )
            variants = expression[variant_key]
            if not isinstance(variants, list) or not all(
                isinstance(variant, dict) for variant in variants
            ):
                raise ValueError(
                    f"{_path_name(path)}.{variant_key} must be a non-empty list "
                    "of partial mappings"
                )
            return _MappingValue(
                path,
                base_mapping,
                mapping_children,
                _categorical_space((*path, "__variant"), variants),
            )
        return _MappingValue(path, base_mapping, mapping_children)

    if isinstance(expression, list):
        raise ValueError(
            f"{_path_name(path)}: use $choices to sample or $fixed to replace a list"
        )

    return _LiteralValue(expression)


class SearchRunSettings(ConfigModel):
    project_root: str = Field(min_length=1)
    study_name: StudyName


def _validate_run_overrides(expression, path=()):
    """Inspect patches and literal replacements before study-owned values are set."""
    if not isinstance(expression, dict):
        return
    reserved = {
        ("run",): {"project_root", "model_name", "study_name"},
        ("run", "outputs"): {"model_path"},
    }
    for key, value in expression.items():
        if key in reserved.get(path, ()):
            field = _path_name((*path, key))
            raise InputError(
                f"Search parameters cannot set run-controlled field {field}"
            )
        if key in {"$choices", "$variants"} and isinstance(value, list):
            for option in value:
                _validate_run_overrides(option, path)
        elif key == "$fixed":
            _validate_run_overrides(value, path)
        elif (*path, key) in reserved:
            _validate_run_overrides(value, (*path, key))


def _scoring_settings(candidate, phase, monitor, model, execution, source):
    """Identify what is scored, independently of training-only losses and model size."""
    if phase.algorithm == "supervised":
        dataset = candidate.datasets[monitor.dataset]
        name = dataset_interface_name(dataset, model.interfaces)
        learning = phase.learning
        settings = learning.model_dump(mode="json", exclude={"datasets"})
        settings.update(learning.datasets[monitor.dataset].model_dump(mode="json"))
        settings["prediction_view"] = execution.training_objective
        settings["target_offset"] = execution.target_offset
    else:
        name = phase_interface(candidate, phase, interfaces=model.interfaces)
        binding = candidate.policy_bindings.get(name)
        if (
            binding is None
            and source is not None
            and candidate.actor_initialization == "attach"
        ):
            binding = source.interface(name).policy
        settings = {"policy": binding.model_dump(mode="json") if binding else None}
        if phase.algorithm == "policy_imitation":
            settings["loss"] = phase.loss.model_dump(mode="json")
            if evaluation_lookback := phase.evaluation_lookback:
                lookback, lag = evaluation_lookback
                settings["lookback"] = {
                    "lag": lag,
                    "columns": lookback.columns,
                    "views": lookback.views,
                }
        elif phase.algorithm == "dpo":
            settings["beta"] = phase.beta
            settings["reference"] = phase.reference.model_dump(mode="json")
        if hasattr(phase.evaluation, "environment"):
            return settings

    if name not in model.interfaces:
        raise ValueError(f"Unknown scoring interface {name!r}")
    interface = model.interfaces[name]
    targets = interface.model_dump(
        mode="json",
        include={
            "target_columns": True,
            "categorical_decoder_special_tokens": True,
            "categorical_hashing": set(interface.target_columns),
            "input_contract": {
                "normalization": True,
                "metadata_config_path": True,
                "cardinality_config": set(interface.target_columns),
            },
        },
    )
    targets["decoder"] = {"prediction_length": interface.decoder.prediction_length}
    settings["targets"] = targets
    return settings


def _preference_episode_sources(candidate, references):
    """Pin the episode declarations used by both branches of held-out pairs."""
    root = Path(candidate.run.project_root)
    manifests = {
        path
        for ref in references
        for path in preference_manifest_paths(candidate.datasets[ref.dataset], ref)
    }
    sources = set()
    for path in sorted(manifests):
        try:
            manifest = load_preferences(root / path)
        except OSError as error:
            raise InputError(
                f"Cannot read DPO evaluation manifest {path!r}: {error}"
            ) from error
        for pair in manifest.pairs:
            sources.update((pair.chosen.source, pair.rejected.source))

    episodes = {}
    for source in sorted(sources):
        name, _, member = source.partition(".")
        dataset = candidate.datasets.get(name)
        if dataset is None:
            raise ValueError(f"Unknown preference episode source {source!r}")
        if dataset.uses_metadata_views:
            # Implicit split names are the intersection across all metadata files.
            episodes[source] = dataset.model_dump(mode="json")
            continue
        # Spans may address a physical source outside the named views.
        part, split = next(
            (
                (key, view.split)
                for alias, view in dataset.views.items()
                for expanded, key in _view_members(dataset, alias, view)
                if expanded == member
            ),
            (member, None),
        )
        if part not in dataset.sources:
            raise ValueError(f"Unknown preference episode source {source!r}")
        episodes[source] = {
            "model_interface": dataset.model_interface,
            "part": part,
            "split": split,
            "source": dataset.sources[part].model_dump(mode="json"),
        }
    return episodes


def _monitor_identity(
    candidate, phase, monitor, model, execution, source, *, default_objective
):
    identity = {
        "algorithm": phase.algorithm,
        "monitor": monitor.model_dump(mode="json"),
        "scoring": _scoring_settings(
            candidate, phase, monitor, model, execution, source
        ),
    }
    if default_objective:
        identity["model_selection"] = phase.model_selection.model_dump(mode="json")
    if hasattr(phase.evaluation, "environment"):
        environment = phase.evaluation.environment
        if isinstance(environment, str):
            environment = candidate.environments[environment]
        identity["environment"] = environment.model_dump(mode="json")
        identity["episodes"] = phase.evaluation.model_dump(
            mode="json",
            include={
                "seeds",
                "max_episode_steps",
                "timeout_seconds",
                "action_selection",
            },
        )
        if phase.algorithm == "grpo" and monitor.metric == "score_mean":
            identity["reward_scale"] = phase.reward_scale
    else:
        if phase.algorithm == "supervised":
            references = [monitor]
        else:
            references = phase.evaluation.sources
        sources = {}
        for ref in references:
            dataset = candidate.datasets[ref.dataset]
            view = dataset.views.get(ref.part)
            if dataset.partition:
                seed = candidate.run.reproducibility.seed
                if seed == "random":
                    raise ValueError(
                        "A generated evaluation partition requires a fixed run seed for search"
                    )
                identity["partition_seed"] = seed
            # Partition membership depends on the entire population before view filtering.
            parts = (
                view.parts
                if view and view.parts and not dataset.partition
                else dataset.sources
            )
            sources[ref.source] = {
                "view": view.model_dump(mode="json") if view else None,
                "partition": dataset.partition.model_dump(mode="json")
                if dataset.partition
                else None,
                "parts": {
                    key: dataset.sources[key].model_dump(mode="json") for key in parts
                },
            }
        identity["sources"] = sources
        if phase.algorithm == "dpo":
            identity["episode_sources"] = _preference_episode_sources(
                candidate, references
            )
    return identity


class CanonicalHyperparameterSearchConfig(ConfigModel):
    """Search controls and a recursive sampler over one canonical train config."""

    model_config = ConfigDict(
        arbitrary_types_allowed=True,
        extra="forbid",
        populate_by_name=True,
    )

    base_config_path: str = Field(min_length=1)
    parameters: dict[str, Any]
    run: SearchRunSettings
    method: Literal["bayesian", "random", "grid"] = "bayesian"
    sampler_seed: RunSeed | None = None
    trials: int | None = Field(default=None, gt=0)
    prune_trials: bool = True
    pruning_warmup_epochs: int | None = Field(default=None, ge=0)
    pruning_warmup_batches: int | None = Field(default=None, ge=0)
    pruning_warmup_iterations: int | None = Field(default=None, ge=0)

    evaluation_inference_config_path: str | None = None
    evaluation_script_path: str | None = None
    evaluation_metric_directions: list[Literal["min", "max"]] | None = None
    evaluation_metrics: list[str] | None = None
    _compiled_config: _CompiledValue = PrivateAttr()
    _objective_identity: dict | None = PrivateAttr(default=None)

    @property
    def evaluation_inference_path(self) -> Path | None:
        if self.evaluation_inference_config_path is None:
            return None
        root = Path(self.run.project_root)
        return (root / self.evaluation_inference_config_path).resolve()

    @property
    def objective_identity(self):
        if self.evaluation_script_path:
            root = Path(self.run.project_root)
            script = (root / self.evaluation_script_path).resolve()
            identity = {
                "script": ProjectFiles(root).name(self.evaluation_script_path),
                "script_sha256": hashlib.sha256(script.read_bytes()).hexdigest(),
                "metrics": self.evaluation_metrics,
            }
            if path := self.evaluation_inference_path:
                identity["inference_config"] = load_composed_yaml_config(str(path))
            if self._objective_identity is not None:
                identity["pruning_monitor"] = self._objective_identity
            return identity
        return self._objective_identity

    @model_validator(mode="after")
    @beartype
    def validate_search_controls(self):
        _validate_run_overrides(self.parameters)
        warmups = (
            self.pruning_warmup_epochs,
            self.pruning_warmup_batches,
            self.pruning_warmup_iterations,
        )
        if sum(value is not None for value in warmups) > 1:
            raise ValueError(
                "Select exactly one pruning warmup unit when configuring warmup"
            )
        if self.evaluation_metrics is None:
            if (
                self.evaluation_metric_directions is not None
                and len(self.evaluation_metric_directions) != 1
            ):
                raise ValueError(
                    "The final phase monitor requires one optimization direction"
                )
            if self.evaluation_script_path is not None:
                raise ValueError("evaluation_script_path requires evaluation_metrics")
        if self.evaluation_metrics is not None:
            if not self.evaluation_metrics:
                raise ValueError("evaluation_metrics cannot be empty")
            if self.evaluation_script_path is None:
                raise ValueError(
                    "evaluation_script_path must be provided if evaluation_metrics "
                    "is defined."
                )
            if self.evaluation_metric_directions is None:
                raise ValueError(
                    "evaluation_metric_directions must be provided if "
                    "evaluation_metrics is defined."
                )
            if len(self.evaluation_metrics) != len(self.evaluation_metric_directions):
                raise ValueError(
                    "evaluation_metrics and evaluation_metric_directions must have "
                    "the same number of values"
                )
            if self.evaluation_inference_config_path is None:
                warnings.warn(
                    "Please provide evaluation_inference_config_path if your "
                    "evaluation_script_path requires inference outputs",
                    stacklevel=2,
                )
        if self.evaluation_script_path is not None and not os.path.exists(
            os.path.join(self.run.project_root, self.evaluation_script_path)
        ):
            raise ValueError(
                f"evaluation_script_path {self.evaluation_script_path!r} does not exist "
                f"under run.project_root {self.run.project_root!r}"
            )
        inference_path = self.evaluation_inference_path
        if inference_path is not None and not inference_path.is_file():
            raise ValueError(
                f"evaluation_inference_config_path {str(inference_path)!r} does not exist"
            )
        return self

    @property
    @beartype
    def search_spaces(self) -> tuple[_SearchSpace, ...]:
        return tuple(self._compiled_config.spaces())

    @beartype
    def grid_size(self) -> int:
        return math.prod(space.grid_size() for space in self.search_spaces)

    def _validate_training_candidate(
        self, values, load_model_config=initialization_model_config
    ) -> SequifierConfig:
        candidate = SequifierConfig.model_validate(values)
        model, execution, source = resolve_execution_settings(
            candidate.model_copy(deep=True), load_model_config
        )
        self._validate_trial_objective(candidate, model, execution, source)
        return candidate

    def _validate_trial_objective(self, candidate, model, execution, source):
        phase = candidate.ordered_phases[-1]
        if (
            self.prune_trials or self.evaluation_script_path is None
        ) and "full" not in candidate.run.logging.metric_tables:
            raise ValueError(
                "Search with a training monitor requires full metric tables"
            )
        if (
            self.prune_trials
            and self.pruning_warmup_iterations
            and phase.algorithm == "supervised"
        ):
            raise ValueError(
                "pruning_warmup_iterations requires a policy objective phase"
            )
        if (
            self.prune_trials
            and self.pruning_warmup_batches
            and phase.algorithm != "supervised"
        ):
            raise ValueError("Use pruning_warmup_iterations for policy updates")
        if (
            self.prune_trials
            and self.pruning_warmup_epochs
            and phase.algorithm
            not in {
                "supervised",
                "policy_imitation",
            }
        ):
            raise ValueError(
                "Epoch warmup requires a supervised or imitation learning objective phase"
            )
        monitor = phase.evaluation.monitor if phase.evaluation else None
        direction = monitor.direction if monitor else "min"
        if self.evaluation_script_path is None:
            if monitor is None:
                raise ValueError(
                    "Search requires a final phase evaluation monitor "
                    "or a custom evaluation script"
                )
            if self.evaluation_metric_directions is None:
                self.evaluation_metric_directions = [direction]
            elif self.evaluation_metric_directions != [direction]:
                raise ValueError(
                    "search direction must match the final phase evaluation monitor"
                )

        elif not self.prune_trials or len(self.evaluation_metrics or ()) != 1:
            return

        # A custom single score can still use the training metric for pruning.
        identity = (
            _monitor_identity(
                candidate,
                phase,
                monitor,
                model,
                execution,
                source,
                default_objective=self.evaluation_script_path is None,
            )
            if monitor and self.evaluation_metric_directions == [direction]
            else {"enabled": False}
        )
        if self._objective_identity is None:
            self._objective_identity = identity
        elif diff := setting_difference(
            self._objective_identity, identity, ordered=True
        ):
            raise ValueError(
                "Search candidates must use the same objective metric, evaluation "
                f"source and scoring settings: {diff}"
            )

    @beartype
    def validate_compiled_search(self) -> None:
        """Check scoring and effective overrides one search dimension at a time."""

        spaces = self.search_spaces
        load_model_config = lru_cache(maxsize=1)(initialization_model_config)

        def validate(description, trial):
            try:
                return self._validate_training_candidate(
                    self._materialized_values(trial, 0), load_model_config
                )
            except (ValidationError, ValueError) as error:
                raise ValueError(
                    "Search parameters produce an invalid "
                    f"training config for {description}:\n{validation_message(error)}"
                ) from error

        def trial_signature(candidate):
            values = candidate.model_dump_json(exclude_unset=True)
            return hashlib.sha256(values.encode()).digest()

        baseline = validate("the baseline candidate", None)
        active_phases = set(baseline.plan)
        baseline_signature = trial_signature(baseline)
        for space in spaces:
            # Unspecified suggestions on a validation trial use the baseline.
            alternatives = space.validation_parameters()[1:]
            if not alternatives:
                raise ValueError(
                    f"{space.name} has only one possible value. Use a fixed override."
                )
            signatures = {baseline_signature}
            for parameter_name, value in alternatives:
                candidate = validate(
                    f"{space.name}={value!r}",
                    _ValidationTrial({parameter_name: value}),
                )
                active_phases.update(candidate.plan)
                signature = trial_signature(candidate)
                if signature in signatures:
                    raise ValueError(
                        f"{space.name}={value!r} produces the same training "
                        "configuration as another choice. Check for overlapping overrides."
                    )
                signatures.add(signature)

        for space in spaces:
            if (
                len(space.path) >= 2
                and space.path[0] == "phases"
                and space.path[1] not in active_phases
                and space.path[1] != "__variant"
            ):
                raise ValueError(f"{space.name} targets a phase never selected by plan")

        if self.method == "grid":
            combinations = self.grid_size()
            if self.trials is not None and self.trials != combinations:
                raise ValueError(
                    "For method='grid', trials must equal the number "
                    f"of configured combinations ({combinations}), got "
                    f"{self.trials}. Remove trials to run the complete grid."
                )

    @beartype
    def _materialized_values(self, trial: Any | None, run_index: int) -> dict[str, Any]:
        values = self._compiled_config.materialize(trial)
        if not isinstance(values, dict):
            raise ValueError("Search parameters must produce a mapping")
        model_override = self.parameters.get("model")
        if isinstance(model_override, dict):
            backbone_override = model_override.get("backbone")
            architecture_override = (
                backbone_override.get("architecture")
                if isinstance(backbone_override, dict)
                else None
            )
            if (
                isinstance(architecture_override, dict)
                and "position_encoding" in architecture_override
                and "position_encoding_scope" not in architecture_override
            ):
                architecture = values["model"]["backbone"]["architecture"]
                if architecture["position_encoding"]["type"] in {
                    "range",
                    "range_concat",
                }:
                    architecture["position_encoding_scope"] = "global"
        values["run"]["project_root"] = self.run.project_root
        trial_count = self.trials if self.trials is not None else self.grid_size()
        values["run"]["model_name"] = (
            f"{self.run.study_name}-run-{run_index:0{len(str(trial_count))}d}"
        )
        values["run"]["study_name"] = self.run.study_name
        # Trial outputs use the study layout. An explicit resume checkpoint is an input.
        values["run"].get("outputs", {}).pop("model_path", None)
        return values

    @beartype
    def sample_trial(self, trial: Any, run_index: int) -> SequifierConfig:
        """Sample and validate one concrete canonical authored training config."""

        values = self._materialized_values(trial, run_index)
        try:
            return self._validate_training_candidate(values)
        except (ValidationError, ValueError) as error:
            try:
                parameters = trial.params
            except AttributeError:
                parameters = {}
            sample = brief(parameters, render=lambda key: f"{key}={parameters[key]!r}")
            raise InputError(
                f"Invalid training config for run {run_index} ({sample or 'no sampled parameters'}).\n"
                f"{validation_message(error)}"
            ) from error


@beartype
def resolve_base_config_path(config_path: str, base_config_path: str) -> str:
    """Resolve a base config relative to the hyperparameter-search entry file."""

    if os.path.isabs(base_config_path):
        return os.path.abspath(base_config_path)
    return os.path.abspath(
        os.path.join(os.path.dirname(os.path.abspath(config_path)), base_config_path)
    )


@beartype
def compile_canonical_hyperparameter_search_config(
    config_path: str,
    config_values: dict[str, Any],
    skip_metadata: bool,
) -> CanonicalHyperparameterSearchConfig:
    """Compile base-training plus recursive parameters into a canonical sampler."""

    base_config_path = resolve_base_config_path(
        config_path,
        config_values["base_config_path"],
    )
    try:
        if skip_metadata:
            base_config = SequifierConfig.model_validate(
                load_composed_yaml_config(base_config_path)
            )
        else:
            base_config = load_train_config_with_source(
                base_config_path,
                {"project_root": config_values.get("run", {}).get("project_root")},
                False,
            ).config
    except ValidationError:
        raise
    except Exception as error:
        raise ValueError(
            f"Unable to load canonical base training config {base_config_path!r} "
            f"referenced by {config_path!r}: {error}"
        ) from error

    search_values = copy.deepcopy(config_values)
    search_values["base_config_path"] = base_config_path
    if isinstance(search_values.get("run"), dict):
        search_values["run"].setdefault("project_root", base_config.run.project_root)
    try:
        base_values = load_composed_yaml_config(base_config_path)
        search_config = CanonicalHyperparameterSearchConfig.model_validate(
            search_values
        )
        base_values["run"]["project_root"] = search_config.run.project_root
        search_config._compiled_config = _compile_value(
            search_config.parameters,
            base_values,
            (),
        )
        search_config.validate_compiled_search()
    except (ValidationError, ValueError, TypeError) as error:
        raise InputError(
            f"Invalid canonical hyperparameter search config {config_path!r}:\n{validation_message(error)}"
        ) from error
    return search_config


__all__ = [
    "CanonicalHyperparameterSearchConfig",
    "compile_canonical_hyperparameter_search_config",
    "resolve_base_config_path",
]
