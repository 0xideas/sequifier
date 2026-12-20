"""Serializable run lifecycle state, independent of the model."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Mapping

from sequifier.artifacts.phase import CommittedPhases
from sequifier.artifacts.reports import HandoffCandidate
from sequifier.diagnostics import InputError, field_diff
from sequifier.runtime.plan import new_run_id


@dataclass(frozen=True)
class RunStateSnapshot:
    values: dict[str, Any]
    committed_count: int


@dataclass
class RunState:
    phase_commits: CommittedPhases
    run_id: str = field(default_factory=new_run_id)
    session_id: str = field(default_factory=new_run_id)
    stopping_state: dict[str, Any] = field(default_factory=dict)
    last_validation_metric: float | None = None
    selection: HandoffCandidate = field(default_factory=HandoffCandidate)
    plan_stopped: bool = False
    integration_stopped: bool = False
    initial_evaluated_phases: list[int] = field(default_factory=list)
    phase_index: int = 0  # Position within the native plan.
    phase_offset: int = 0  # Original index of the first phase in the plan.
    phase_epoch: int = 0
    phase_epoch_complete: bool = False
    phase_has_labels: bool = False
    source_index: int = 0
    source_scheduler_state: dict[str, Any] = field(default_factory=dict)
    iterator_positions: dict[str, int] = field(default_factory=dict)
    epoch: int = 0
    batch: int = 0
    global_step_offset: int = 0
    global_batch_step: int = 0
    optimizer_step: int = 0
    accumulation_index: int = 0
    backbone_parent_revision_id: str | None = None

    @property
    def global_step(self) -> int:
        return self.global_step_offset + self.global_batch_step

    def snapshot(self) -> RunStateSnapshot:
        values = {
            key: value for key, value in vars(self).items() if key != "phase_commits"
        }
        # Observing an improvement replaces the frozen candidate and its CPU
        # snapshot. Rollback only needs the reference to the prior candidate.
        candidate = self.selection
        return RunStateSnapshot(
            deepcopy(values, {id(candidate): candidate}), len(self.phase_commits)
        )

    def restore(self, snapshot: RunStateSnapshot) -> None:
        if snapshot.committed_count != len(self.phase_commits):
            raise ValueError("Cannot roll back across a committed phase boundary")
        candidate = snapshot.values["selection"]
        self.__dict__.update(deepcopy(snapshot.values, {id(candidate): candidate}))

    def state_dict(self) -> dict[str, Any]:
        values = self.snapshot().values
        values["selection"] = vars(values["selection"])
        values["phase_commits"] = self.phase_commits.records()
        return values

    @classmethod
    def from_state_dict(cls, state: Mapping[str, Any], phases) -> "RunState":
        # Older checkpoints have no evidence of labels in the unfinished phase.
        state = {"phase_has_labels": False, **state}
        fields = cls.__dataclass_fields__
        if state.keys() != fields.keys():
            raise InputError(
                f"Unexpected or missing run-state fields: {field_diff(fields, state)}"
            )
        values = deepcopy(dict(state))
        values["selection"] = HandoffCandidate(**values["selection"])
        values["phase_commits"] = CommittedPhases.load(
            phases, values["phase_commits"], offset=values["phase_offset"]
        )
        return cls(**values)
