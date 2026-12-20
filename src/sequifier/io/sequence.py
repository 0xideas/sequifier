"""Columnar demonstrations with optional transition capabilities.

These records describe data, independently of the simulator, collection context
length, prediction bindings, preprocessing or the algorithm that will consume it.
"""

import json
from dataclasses import dataclass
from functools import cached_property
from typing import Annotated, TypeAlias

import numpy as np
import polars as pl
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    InstanceOf,
    JsonValue,
    PlainSerializer,
    StrictBool,
    StrictInt,
    TypeAdapter,
    model_validator,
)

from sequifier.config.column_names import NEXT_ACTION_OFFSET
from sequifier.diagnostics import InputError, brief
from sequifier.io.values import DomainValue, domain_scalar

INLINE_STATIC_LIMIT = 4096


def inline_static_records(rows):
    """Keep small scalar tables in their owning sequence manifest."""
    records = []
    size = 2
    for row in rows:
        if not all(
            isinstance(value, (int, float, str, bool, type(None)))
            for value in row.values()
        ):
            return None
        size += len(json.dumps(row)) + (2 if records else 0)
        if size > INLINE_STATIC_LIMIT:
            return None
        records.append(row)
    return records or None


def episode_identity(sequence_id, label=None):
    """Use a recorded domain label or the sequence coordinate as its external ID."""
    identity = str(sequence_id if label is None else domain_scalar(label, "episode ID"))
    if not identity:
        raise ValueError("episode ID must be nonempty")
    return identity


def register_sequence_name(names, sequence_id, name):
    """Check that one integer coordinate denotes one sequence across sources."""
    previous = names.setdefault(sequence_id, name)
    if previous != name:
        raise ValueError(
            f"sequenceId {sequence_id} refers to both {previous!r} and {name!r}"
        )


def validate_sequence_ids(frame, column="sequenceId"):
    ids = frame[column]
    if not ids.dtype.is_integer() or ids.null_count():
        raise ValueError(f"{column} must contain non-null integers")
    # Match the signed tensor coordinates used by prepared and supervised data.
    ids.cast(pl.Int64, strict=True)


def validate_static_coverage(sequence_ids, counts):
    """Require one static row for each sequence participating in this operation."""
    bad = [sequence for sequence in sequence_ids if counts.get(sequence, 0) != 1]
    if bad:
        raise InputError(
            "Static data requires one row per selected sequenceId. "
            f"Row counts: {brief(f'{key}={counts.get(key, 0)}' for key in sorted(bad))}"
        )


def select_static_rows(static, sequence_ids):
    validate_sequence_ids(static)
    selected = set(sequence_ids)
    static = static.filter(pl.col("sequenceId").is_in(selected))
    counts = dict(static.group_by("sequenceId").len().iter_rows())
    validate_static_coverage(selected, counts)
    return static


def ordered_sequence_rows(frame, position_column="itemPosition"):
    """Share explicit temporal ordering and gap validation across table consumers."""
    if position_column not in frame.columns:
        raise ValueError(f"Missing coordinate {position_column}")
    positions = frame[position_column]
    if not positions.dtype.is_integer() or positions.null_count():
        raise ValueError(f"{position_column} must contain non-null integers")
    if not positions.is_sorted():
        frame = frame.sort(position_column)
    values = frame[position_column].to_list()
    if values and (
        values[0] < 0
        or any(right != left + 1 for left, right in zip(values, values[1:]))
    ):
        raise ValueError(
            f"{position_column} must be nonnegative, unique and contiguous within a sequence"
        )
    return frame


class TransitionColumns(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    rewards: tuple[float, ...] | None = None
    terminated: tuple[StrictBool, ...] | None = None
    truncated: tuple[StrictBool, ...] | None = None

    def at(self, index: int) -> dict:
        """Read a transition without inventing absent capabilities."""
        return {
            name: values[index] if values is not None else None for name, values in self
        }


class ContextObservation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    observation: dict[str, JsonValue]
    masked: StrictBool = False
    previous_action: dict[str, DomainValue] | None = None
    reward: float | None = None
    desired_return: float | None = None

    def return_before(self, following, gamma):
        if self.reward is not None:
            return self.reward + gamma * following
        if self.desired_return is not None:
            return self.desired_return
        raise ValueError(
            "Return-conditioned history requires rewards or recorded budgets"
        )


@dataclass(frozen=True, slots=True)
class EpisodeDecision:
    decision_position: int
    target_position: int
    action: dict[str, DomainValue]
    reward: float | None
    terminated: bool | None
    truncated: bool | None


MediaColumn: TypeAlias = Annotated[
    InstanceOf[np.ndarray],
    PlainSerializer(lambda array: array.tolist(), return_type=list, when_used="json"),
]


class SequenceEpisode(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    sequence_id: StrictInt | None = Field(default=None, ge=-(2**63), lt=2**63)
    episode_id: str = Field(min_length=1)
    context: tuple[ContextObservation, ...] = ()
    first_position: StrictInt = Field(default=0, ge=0)
    # Original episode position corresponding to itemPosition zero after import.
    episode_offset: StrictInt = Field(default=0, ge=0)
    observations: dict[str, MediaColumn | tuple[JsonValue, ...]] = Field(min_length=1)
    observation_masks: tuple[StrictBool, ...] = ()
    incoming_actions: tuple[dict[str, DomainValue] | None, ...]
    static_inputs: dict[str, JsonValue] = Field(default_factory=dict)
    group_id: str | None = None
    collection: tuple[dict[str, JsonValue] | None, ...] | None = None
    transitions: TransitionColumns | None = None

    @model_validator(mode="after")
    def validate_sequence(self):
        length = len(self.actions)
        rows = length + 1
        if "observation_masks" not in self.model_fields_set:
            object.__setattr__(self, "observation_masks", (False,) * rows)
        if (
            not length
            or len(self.observation_masks) != rows
            or any(
                len(values) != rows
                or (
                    not isinstance(values, np.ndarray)
                    and any(
                        value is None and not masked
                        for value, masked in zip(
                            values, self.observation_masks, strict=True
                        )
                    )
                )
                for values in self.observations.values()
            )
        ):
            raise ValueError("N actions require N + 1 observations and masks")
        if set(self.observations) & set(self.static_inputs):
            raise ValueError("static and temporal features must be disjoint")
        if (self.episode_position and self.previous_action is None) or any(
            action is None for action in self.incoming_actions[1:]
        ):
            raise ValueError("Only a reset row may omit its incoming action")
        if self.collection is not None and len(self.collection) != length:
            raise ValueError("Collection diagnostics must align with arrivals")
        transitions = self.transitions
        if transitions is None:
            return self
        for field, values in transitions:
            if values is not None and len(values) != length:
                raise ValueError(f"transition {field} must match sequence length")
        if any(
            any(flags[:-1])
            for flags in (transitions.terminated, transitions.truncated)
            if flags
        ):
            raise ValueError("A sequence cannot continue after an episode boundary")
        return self

    @cached_property
    def actions(self):
        return self.incoming_actions[1:]

    @property
    def previous_action(self):
        return self.incoming_actions[0]

    @property
    def starts_episode(self):
        return self.episode_position == 0 and self.previous_action is None

    @property
    def episode_position(self) -> int:
        """Position of the first observation on the original episode timeline."""
        return self.episode_offset + self.first_position

    @property
    def positions(self):
        return range(self.first_position, self.first_position + len(self.actions) + 1)

    def decision(self, step: int) -> EpisodeDecision:
        """Read the action and available outcomes of one episode-local decision."""
        if not 0 <= step < len(self.actions):
            raise IndexError(step)
        position = self.first_position + step
        action = self.incoming_actions[step + NEXT_ACTION_OFFSET]
        assert action is not None
        outcome = self.transitions.at(step) if self.transitions else {}
        return EpisodeDecision(
            decision_position=position,
            target_position=position + NEXT_ACTION_OFFSET,
            action=action,
            reward=outcome.get("rewards"),
            terminated=outcome.get("terminated"),
            truncated=outcome.get("truncated"),
        )

    def observation(self, index: int) -> dict:
        return {column: values[index] for column, values in self.observations.items()}

    def initial_context(self, context_length: int) -> tuple[ContextObservation, ...]:
        """History that fits alongside the first decision's current observation."""
        return self.context[1 - context_length :] if context_length > 1 else ()

    def remaining_horizon(self, finite_horizon: int | None) -> int | None:
        # A seeded continuation at position zero has no known episode offset.
        if finite_horizon is None:
            return None
        if self.episode_position == 0 and not self.starts_episode:
            return None
        return finite_horizon - self.episode_position

    def return_length(self, finite_horizon: int | None) -> int | None:
        if self.transitions is None or self.transitions.rewards is None:
            return None
        length = len(self.actions)
        remaining = self.remaining_horizon(finite_horizon)
        if remaining is not None:
            if remaining <= 0:
                return None
            if length >= remaining:
                return remaining
        if self.transitions.terminated is not None and self.transitions.terminated[-1]:
            return length
        return None


class ProjectedEpisode(SequenceEpisode):
    """Physical table columns can be empty for an image-only observation schema."""

    observations: dict[str, MediaColumn | tuple[JsonValue, ...]]


# Sequence metadata carries the history supplied when collection starts.
CONTEXT_RECORDS = TypeAdapter(tuple[ContextObservation, ...])


def seed_metadata(context, *, episode_offset=0):
    seed = {}
    if context:
        seed["context"] = CONTEXT_RECORDS.dump_json(context).decode()
    if episode_offset:
        seed["episode_offset"] = episode_offset
    return seed
