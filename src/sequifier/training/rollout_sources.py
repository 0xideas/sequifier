"""Resolve a phase's sequence inputs after its producer has committed."""

import shutil
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from sequifier.artifacts.dependencies import DependencyManifest
from sequifier.config.policy_train_config import SequenceSourceConfig
from sequifier.config.train_config import (
    DatasetPartSpecModel,
    RolloutPhaseSource,
    SequencePartSpecModel,
    resolved_source_type,
)
from sequifier.runtime.plan import continuation_groups
from sequifier.training.distributed_strategy import on_writer


def first_consumer(config):
    """Locate the first optimizer group that needs a produced dataset."""
    if not any(
        isinstance(source, RolloutPhaseSource)
        for dataset in config.datasets.values()
        for source in dataset.sources.values()
    ):
        return None
    from sequifier.config.training_resolution import _active_datasets
    from sequifier.rl.prepared_inputs import PreparedTrainingInputs

    positions = {name: index for index, name in enumerate(config.plan)}
    inputs = PreparedTrainingInputs(config.run.project_root)
    root = Path(config.run.project_root).resolve()
    first = None
    for index, phases in continuation_groups(
        config.ordered_phases, group_supervised=True
    ):
        for phase in phases:
            datasets = _active_datasets(config, [phase], root, inputs)
            for name, dataset in datasets.items():
                for source in dataset.sources.values():
                    if not isinstance(source, RolloutPhaseSource):
                        continue
                    producer = config.phases.get(source.phase)
                    if positions.get(source.phase, index) >= index or not getattr(
                        getattr(producer, "collection", None), "output", None
                    ):
                        raise ValueError(
                            f"{name} requires a preceding collection phase with sequence output"
                        )
                    if (
                        phase.algorithm == "supervised"
                        and resolved_source_type(source) != "prepared"
                    ):
                        raise ValueError(
                            f"{name} requires preprocessing_config_path for supervised learning"
                        )
                    if first is None:
                        first = index
    return first


@dataclass
class PendingGroup:
    index: int
    phases: list

    @classmethod
    def planned(cls, config, start):
        phases = config._rollout_plan.ordered_phases[start:]
        return [
            cls(start + i, group)
            for i, group in continuation_groups(phases, group_supervised=True)
        ]

    def compile(self, parent, completed, incoming, prepared, strategy, run_id, scope):
        from sequifier.artifacts.run_checkpoint import checkpoint_path
        from sequifier.config.training_resolution import (
            _active_datasets,
            resolve_training_run,
        )
        from sequifier.planning.preprocessing import prepare_rollout
        from sequifier.rl.prepared_inputs import PreparedTrainingInputs
        from sequifier.training.phase_runners import compile_phase_group

        authored = parent._rollout_plan.model_copy(deep=True)
        root = Path(parent.project_root)
        authored.datasets = _active_datasets(authored, self.phases, root, prepared)
        workspace = checkpoint_path(parent).parent / f".prepare-{run_id}-{self.index}"
        prepared_parts = {}

        def open_workspace():
            # Recreate at the same path when an in-progress phase resumes.
            if workspace.exists():
                shutil.rmtree(workspace)
            workspace.mkdir(parents=True)
            scope.callback(shutil.rmtree, workspace)

        dependencies = DependencyManifest(root)
        for dataset in authored.datasets.values():
            for part, source in dataset.sources.items():
                if not isinstance(source, RolloutPhaseSource):
                    continue
                try:
                    commit = completed[authored.plan.index(source.phase)]
                except (ValueError, IndexError):
                    raise ValueError(
                        f"Uncommitted rollout producer {source.phase!r}"
                    ) from None
                path = commit.result["provenance"]["sequence_manifest"]
                data = prepared.source(SequenceSourceConfig(manifest_path=path), root)
                dependencies.merge(data.dependencies)
                if source.preprocessing_config_path:
                    recipe = root / source.preprocessing_config_path
                    key = (path, recipe)
                    if key not in prepared_parts:
                        if not prepared_parts:
                            on_writer(strategy, open_workspace)
                        destination = workspace / f"part-{len(prepared_parts)}"
                        metadata, inputs = on_writer(
                            strategy,
                            partial(
                                prepare_rollout, data, recipe, parent.seed, destination
                            ),
                        )
                        prepared_parts[key] = metadata
                        dependencies.include(inputs)
                    metadata = prepared_parts[key]
                    dataset.sources[part] = DatasetPartSpecModel(
                        type="prepared", metadata_config_path=str(metadata)
                    )
                else:
                    dataset.sources[part] = SequencePartSpecModel(
                        type="sequence", manifest_path=path
                    )
        authored.plan = [phase.name for phase in self.phases]
        authored.run.reproducibility.seed = parent.seed
        authored.initialize_from = incoming
        authored.actor_initialization = "attach"
        authored.run.execution.precision.layer_type_dtypes = (
            parent.execution.options.layer_type_dtypes
        )
        resolved = resolve_training_run(authored, phase_handoff=True)
        from sequifier.config.naming import supervised_phase_seed

        for offset, phase in enumerate(resolved.training_plan):
            if phase.algorithm == "supervised":
                phase.resolved_seed = supervised_phase_seed(
                    parent.seed, self.index + offset
                )
        group_inputs = PreparedTrainingInputs.for_run(resolved)
        scope.enter_context(group_inputs.run_scope())
        group = compile_phase_group(
            resolved, resolved.training_plan, self.index, group_inputs
        )
        return group, dependencies, workspace
