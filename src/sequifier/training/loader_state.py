"""Aggregate exact loader-generator and iterator state."""

from __future__ import annotations

from sequifier.artifacts.run_checkpoint import LoaderState
from sequifier.diagnostics import InputError, field_diff
from sequifier.training.runtime import DatasetRuntimeRegistry


class LoaderStateService:
    def state_dict(self, datasets: DatasetRuntimeRegistry) -> LoaderState:
        return LoaderState(
            parts={
                dataset_name: {
                    part_name: part.loader_state_dict()
                    for part_name, part in dataset.parts.items()
                }
                for dataset_name, dataset in datasets.items()
            }
        )

    def load_state_dict(
        self,
        datasets: DatasetRuntimeRegistry,
        state: LoaderState,
        *,
        resume_from_iterator_start: bool,
    ) -> None:
        expected = set(datasets)
        if state.parts.keys() != expected:
            raise InputError(
                f"Checkpoint loader datasets differ: {field_diff(expected, state.parts)}."
            )
        for dataset_name, part_states in state.parts.items():
            dataset = datasets.resolve(dataset_name)
            if part_states.keys() != dataset.parts.keys():
                raise InputError(
                    f"Checkpoint loader parts differ for {dataset_name!r}: "
                    f"{field_diff(dataset.parts, part_states)}."
                )
            for part_name, part_state in part_states.items():
                dataset.parts[part_name].load_loader_state_dict(
                    part_state,
                    resume_from_iterator_start=resume_from_iterator_start,
                )
