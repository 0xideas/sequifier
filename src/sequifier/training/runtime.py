"""Dataset, part, source, and dataset-specific freezing runtime structures."""

from __future__ import annotations

import random
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field, replace
from itertools import islice
from typing import Any, Literal, TypeVar

import torch
import torch.distributed as dist
from loguru import logger
from torch import nn
from torch.utils.data import DataLoader

from sequifier.config.learning_config import DatasetLearningConfig
from sequifier.config.train_config import (
    ResolvedDatasetTrainingSpec,
    ResolvedModelInterface,
    ResolvedSequifierConfig,
    ResolvedTrainingPhase,
    ResolvedTrainingSource,
    SelectedObjectiveConfig,
    dataset_part_view,
)
from sequifier.diagnostics import InputError
from sequifier.io.batch import SequifierBatch
from sequifier.io.folder_dataset import load_folder_dataset
from sequifier.io.memory_budget import DataLoadingBudget, plan_data_loading
from sequifier.io.output_paths import run_manifest_path
from sequifier.io.sequifier_dataset_from_file import SequifierDatasetFromFile
from sequifier.io.window_dataset import WindowDataset
from sequifier.model.network import ComposableTransformerNetwork, GenerationRequest
from sequifier.model.parameter_catalog import ParameterCatalog
from sequifier.objectives import CausalObjective, Objective, create_objective
from sequifier.training.augmentation import augments_teacher_prefix
from sequifier.training.criteria import unreduced_criterion
from sequifier.training.loss_plan import LossPlan, Readouts
from sequifier.training.mixing import ProportionalMix
from sequifier.training.plan import (
    CompiledSupervisedPhase,
    PhaseLoading,
    SupervisedRunPlan,
)
from sequifier.typechecking import beartype


@dataclass(frozen=True)
class RuntimeBatch:
    dataset: str
    part: str
    batch: SequifierBatch


@dataclass
class PartLoaderFactory:
    config: ResolvedSequifierConfig
    dataset_name: str
    part_name: str
    memory_budget: DataLoadingBudget
    curriculum_eligible: bool
    _loading: PhaseLoading | None = field(default=None, init=False)
    _batch_counts: dict[tuple[PhaseLoading, str], int] = field(
        default_factory=dict, init=False
    )
    loaders: dict[Literal["training", "validation"], DataLoader] = field(
        default_factory=dict,
        init=False,
    )
    generators: dict[Literal["training", "validation"], torch.Generator] = field(
        default_factory=dict,
        init=False,
    )

    def _build_dataset(
        self, loading: PhaseLoading, split: Literal["training", "validation"]
    ):
        data_loading = self.config.run.execution.supervised_settings.data_loading
        curriculum_column = (
            loading.curriculum_column
            if split == "training" and self.curriculum_eligible
            else None
        )
        dataset_config = dataset_part_view(
            self.config,
            self.dataset_name,
            self.part_name,
            batch_size=loading.batch_size(split),
            window_stride=loading.window_stride,
            generation_steps=loading.generation_steps,
            curriculum_column=curriculum_column,
        )
        part = dataset_config.part
        path = part.split_paths.get(split)
        if path is None:
            raise ValueError(
                f"Part {self.dataset_name}.{self.part_name} has no {split} path"
            )
        shuffle = split == "training"
        if part.storage_form == "indexed":
            from sequifier.io.sequifier_dataset_from_indexed import load_indexed_dataset

            dataset = load_indexed_dataset(path, dataset_config, shuffle=shuffle)
        elif part.storage_form == "file":
            if self.config.run.execution.supervised_settings.distribution.distributed:
                raise ValueError(
                    "Distributed training is not supported with single-file parts"
                )
            index = part.metadata.split_index_for_path(path, self.config.project_root)
            if index is not None:
                dataset_config = replace(
                    dataset_config,
                    storage_layout=part.metadata.layout_for_split(index),
                )
            dataset = SequifierDatasetFromFile(path, dataset_config, shuffle=shuffle)
        else:
            dataset = load_folder_dataset(path, dataset_config, shuffle=shuffle)
        if loading.generation_steps is not None:
            logger.info(
                f"{self.dataset_name}.{self.part_name} ({split}): {dataset.sample_count} "
                f"eligible seeds for {loading.generation_steps}-step generation"
            )
        self.memory_budget.validate_dataset(
            f"{self.dataset_name}.{self.part_name}.{split}",
            dataset,
            data_loading.num_workers,
        )
        return dataset

    def count_batches(
        self, loading: PhaseLoading, split: Literal["training", "validation"]
    ) -> int:
        # The dataset emits pre-batched items and the loader uses batch_size=None.
        key = (loading, split)
        if key not in self._batch_counts:
            with logger.contextualize(dataset=self.dataset_name):
                self._batch_counts[key] = len(self._build_dataset(loading, split))
        return self._batch_counts[key]

    @beartype
    def build(
        self, phase: CompiledSupervisedPhase, split: Literal["training", "validation"]
    ) -> DataLoader:
        if self._loading != phase.loading:
            self.loaders.clear()
            self._loading = phase.loading
        if split in self.loaders:
            return self.loaders[split]
        with logger.contextualize(dataset=self.dataset_name):
            try:
                dataset = self._build_dataset(phase.loading, split)
            except (ValueError, KeyError, FileNotFoundError) as error:
                if phase.selection != "proportional" or split != "training":
                    raise
                raise ValueError(
                    f"phases.{phase.name} {split} source "
                    f"{self.dataset_name}.{self.part_name}: {error}"
                ) from error
        data_loading = self.config.run.execution.supervised_settings.data_loading
        generator = self.generators.get(split)
        if generator is None:
            generator = torch.Generator().manual_seed(
                self.config.seed
                + (10_001 if split == "training" else 10_002)
                + list(self.config.dataset_training).index(self.dataset_name) * 101
                + list(self.config.dataset_training[self.dataset_name].parts).index(
                    self.part_name
                )
            )
            self.generators[split] = generator
        loader = DataLoader(
            dataset,
            batch_size=None,
            sampler=None,
            num_workers=data_loading.num_workers,
            pin_memory=self.config.device not in {"mps", "cpu"},
            prefetch_factor=4 if data_loading.num_workers > 0 else None,
            persistent_workers=data_loading.num_workers > 0,
            generator=generator,
        )
        self.loaders[split] = loader
        return loader


@dataclass
class DatasetPartRuntime:
    name: str
    factory: PartLoaderFactory
    iterator_positions: dict[str, int] = field(default_factory=dict)
    iterator_start_states: dict[str, torch.Tensor] = field(default_factory=dict)
    _restore_from_iterator_start: set[str] = field(default_factory=set)

    @property
    def loaders(self) -> dict[Literal["training", "validation"], DataLoader]:
        return self.factory.loaders

    @property
    def loader_generators(
        self,
    ) -> dict[Literal["training", "validation"], torch.Generator]:
        return self.factory.generators

    @property
    def source_metadata(self) -> dict[str, Any]:
        part = self.factory.config.dataset_training[self.factory.dataset_name].parts[
            self.name
        ]
        return {
            "storage_form": part.storage_form,
            "split_paths": dict(part.split_paths),
        }

    def loader(
        self, phase: CompiledSupervisedPhase, split: Literal["training", "validation"]
    ) -> DataLoader:
        return self.factory.build(phase, split)

    def iter_loader(
        self, phase: CompiledSupervisedPhase, split: Literal["training", "validation"]
    ) -> Iterator[Any]:
        loader = self.loader(phase, split)
        generator = self.factory.generators[split]
        if split == "training" and phase.selection == "proportional":
            # The pass number and batch offset fully determine window order.
            # Opening a pass (possibly during lookahead) must not advance the
            # checkpointed generator on a restart or at a dataset boundary.
            self._restore_from_iterator_start.discard(split)
            self.iterator_start_states.pop(split, None)
            state = generator.get_state()
            try:
                iterator = iter(loader)
            finally:
                generator.set_state(state)
            yield from iterator
            return
        if split in self._restore_from_iterator_start:
            generator.set_state(self.iterator_start_states[split])
            self._restore_from_iterator_start.remove(split)
        else:
            self.iterator_start_states[split] = generator.get_state().clone()
        yield from loader

    def loader_state_dict(self) -> dict[str, Any]:
        return {
            "generators": {
                split: generator.get_state()
                for split, generator in self.factory.generators.items()
            },
            "iterator_positions": dict(self.iterator_positions),
            "iterator_start_states": dict(self.iterator_start_states),
        }

    def load_loader_state_dict(
        self,
        state: dict[str, Any],
        *,
        resume_from_iterator_start: bool,
    ) -> None:
        for split, generator_state in state["generators"].items():
            generator = self.factory.generators.get(split)
            if generator is None:
                generator = torch.Generator()
                self.factory.generators[split] = generator
            generator.set_state(generator_state)
        self.iterator_positions = {
            str(key): int(value) for key, value in state["iterator_positions"].items()
        }
        self.iterator_start_states = {
            str(key): value for key, value in state["iterator_start_states"].items()
        }
        # Mid-epoch recovery replays training batches. Validation runs to completion
        # before a checkpoint and starts its next iterator from the saved generator.
        self._restore_from_iterator_start = (
            {"training"} & self.iterator_start_states.keys()
            if resume_from_iterator_start
            else set()
        )


@dataclass
class DatasetMetrics:
    training_batches: int = 0
    evaluation_batches: int = 0


@dataclass
class DatasetRuntime:
    name: str
    config: ResolvedDatasetTrainingSpec
    interface_name: str
    interface: ResolvedModelInterface
    objective: Objective
    parts: dict[str, DatasetPartRuntime]
    criteria: dict[str, nn.Module]
    learning: DatasetLearningConfig
    frozen_parameter_ids: frozenset[int]
    class_share_columns: tuple[str, ...] = ()
    generation: GenerationRequest | None = None
    horizontal_tokens_per_sample: int = 0
    metrics: DatasetMetrics = field(default_factory=DatasetMetrics)
    augmented_teacher_prefix: bool = False
    loss_plan: LossPlan | None = field(default=None, init=False, repr=False)
    readouts: Readouts | None = field(default=None, init=False, repr=False)


class DatasetRuntimeRegistry:
    def __init__(self, datasets: dict[str, DatasetRuntime]) -> None:
        if not datasets:
            raise ValueError("A training run requires at least one dataset.")
        self._datasets = dict(datasets)

    def resolve(self, dataset_name: str) -> DatasetRuntime:
        try:
            return self._datasets[dataset_name]
        except KeyError as error:
            raise ValueError(f"Unknown dataset runtime {dataset_name!r}.") from error

    def __iter__(self):
        return iter(self._datasets)

    def __len__(self) -> int:
        return len(self._datasets)

    def values(self):
        return self._datasets.values()

    def items(self):
        return self._datasets.items()


@dataclass(frozen=True)
class PhaseTrainabilityPlan:
    """Phase-owned update masks expressed as stable parameter catalog IDs."""

    parameter_ids_by_dataset: dict[str, frozenset[str]]
    trainable_ids: frozenset[str]

    @classmethod
    @beartype
    def resolve(
        cls,
        config: ResolvedSequifierConfig,
        network: ComposableTransformerNetwork,
        phase: ResolvedTrainingPhase,
        catalog: ParameterCatalog,
    ) -> PhaseTrainabilityPlan:
        active = {ref.dataset for ref in phase.sources}
        backbone = catalog.parameter_ids(network.backbone.parameters())
        by_dataset = {
            name: backbone
            | catalog.parameter_ids(
                network.interfaces[dataset.model_interface].parameters()
            )
            for name, dataset in config.dataset_training.items()
        }
        eligible = set().union(*(by_dataset[name] for name in active))
        default = phase.trainability.policy("model").frozen_ids(catalog, eligible)
        masks = {}
        trainable = set()
        for name, candidates in by_dataset.items():
            frozen = frozenset()
            if name in active:
                override = phase.trainability.by_dataset.get(name)
                frozen = (
                    override.roles["model"].frozen_ids(catalog, candidates)
                    if override and "model" in override.roles
                    else default & candidates
                )
                selected = {
                    key
                    for key in candidates - frozen
                    if catalog.parameter(key).requires_grad
                }
                if not selected:
                    raise ValueError(f"Dataset {name!r} leaves no trainable parameters")
                trainable.update(selected)
            masks[name] = frozen
        return cls(masks, frozenset(trainable))

    @beartype
    def bind(self, catalog: ParameterCatalog) -> dict[str, frozenset[int]]:
        return {
            dataset_name: frozenset(
                id(catalog.parameter(parameter_id)) for parameter_id in parameter_ids
            )
            for dataset_name, parameter_ids in self.parameter_ids_by_dataset.items()
        }


@dataclass
class TrainingSourceRuntime:
    config: ResolvedTrainingSource
    dataset: DatasetRuntime
    part_names: tuple[str, ...]
    phase: CompiledSupervisedPhase

    @beartype
    def _loaders(self, split: Literal["training", "validation"]):
        return [
            (part_name, self.dataset.parts[part_name].loader(self.phase, split))
            for part_name in self.part_names
        ]

    @beartype
    def set_epoch(self, epoch: int, split: Literal["training", "validation"]):
        for _, loader in self._loaders(split):
            dataset = loader.dataset
            if isinstance(dataset, WindowDataset):
                # This loader may have served a resumed pass in an earlier phase.
                dataset.set_start_batch(0)
                dataset.set_epoch(epoch)

    @beartype
    def iter_batches(
        self, split: Literal["training", "validation"] = "training", *, offset: int = 0
    ) -> Iterator[RuntimeBatch]:
        for part_name, loader in self._loaders(split):
            if offset and offset >= len(loader):
                offset -= len(loader)
                continue
            batches = self.dataset.parts[part_name].iter_loader(self.phase, split)
            if offset:
                if isinstance(loader.dataset, WindowDataset):
                    loader.dataset.set_start_batch(offset)
                else:
                    batches = islice(batches, offset, None)
                offset = 0
            for batch in batches:
                if not isinstance(batch, SequifierBatch):
                    raise TypeError(
                        "Sequifier loaders must yield SequifierBatch, got "
                        f"{type(batch).__name__}"
                    )
                yield RuntimeBatch(self.dataset.config.name, part_name, batch)

    def proportional_stream(
        self, consumed: int, planned: int
    ) -> Iterator[RuntimeBatch]:
        """Validate even zero-quota views and seek once to the committed batch."""
        lengths = [len(loader) for _, loader in self._loaders("training")]
        name = f"{self.phase.name}: {self.config.source}"
        if not lengths or not all(lengths):
            raise InputError(f"{name} has no usable batches")
        size = sum(lengths)
        if planned:
            logger.info(
                f"{name} has {size} batches per pass, {planned} planned across the "
                f"phase, {max(0, planned - size)} batches from repeat passes"
            )
        else:
            logger.warning(f"{name} receives no batches in the planned phase")
        return self._iter_passes(size, consumed)

    def _iter_passes(self, size: int, consumed: int) -> Iterator[RuntimeBatch]:
        completed, offset = divmod(consumed, size)
        while True:
            self.set_epoch(completed + 1, "training")
            # A shortened pass would invalidate the offsets used for recovery.
            batches = self.iter_batches(offset=offset)
            for _, batch in zip(range(offset, size), batches, strict=True):
                yield batch
            completed += 1
            offset = 0

    @beartype
    def num_batches(self, split: Literal["training", "validation"] = "training"):
        return sum(len(loader) for _, loader in self._loaders(split))


@beartype
def _criterion_modules(
    learning: DatasetLearningConfig,
    interface: ResolvedModelInterface,
    device: torch.device,
) -> dict[str, nn.Module]:
    modules = {}
    for target, name in learning.criterion.items():
        kwargs: dict[str, Any] = {}
        if learning.class_weights is not None and target in learning.class_weights:
            weights = torch.tensor(learning.class_weights[target])
            if weights.numel() == interface.n_classes[target]:
                weights = weights[interface.target_decoder_ids[target]]
            kwargs["weight"] = weights
        modules[target] = unreduced_criterion(name, **kwargs).to(device)
    return modules


def build_dataset_parts(
    config: ResolvedSequifierConfig,
    plan: SupervisedRunPlan,
    memory_budget: DataLoadingBudget,
) -> dict[str, dict[str, DatasetPartRuntime]]:
    training_parts = {
        (name, part)
        for phase in plan.phases
        for name, part, role in phase.part_roles()
        if role == "training"
    }
    return {
        name: {
            part: DatasetPartRuntime(
                part,
                PartLoaderFactory(
                    config, name, part, memory_budget, (name, part) in training_parts
                ),
            )
            for part in dataset.parts
        }
        for name, dataset in config.dataset_training.items()
    }


def _validate_sources(plan, parts):
    for phase in plan.phases:
        for name, part, role in phase.part_roles():
            try:
                factory = parts[name][part].factory
                if not factory.count_batches(phase.loading, role):
                    raise ValueError("no compatible model windows")
            except (ValueError, KeyError, FileNotFoundError) as error:
                raise ValueError(
                    f"phases.{phase.name} {role} source {name}.{part}: {error}"
                ) from error


@dataclass(frozen=True)
class PreparedSupervisedGroup:
    config: ResolvedSequifierConfig
    plan: SupervisedRunPlan
    parts: dict[str, dict[str, DatasetPartRuntime]]

    @classmethod
    def compile(cls, config: ResolvedSequifierConfig, *, validate_sources=False):
        from sequifier.training.scheduler_budgets import resolve_scheduler_budgets

        config = config.model_copy()
        checking_publication = run_manifest_path(config).is_file()
        with logger.contextualize(training_preflight=checking_publication):
            plan = SupervisedRunPlan.from_config(config)
            parts = build_dataset_parts(config, plan, plan_data_loading(config))
            if validate_sources:
                _validate_sources(plan, parts)
            plan = resolve_scheduler_budgets(plan, config, parts)
        config.training_plan = list(plan.phases)
        return cls(config, plan, parts)


def build_dataset_runtimes(
    config: ResolvedSequifierConfig,
    phase: CompiledSupervisedPhase,
    device: torch.device,
    *,
    parts: dict[str, dict[str, DatasetPartRuntime]],
    metrics: dict[str, DatasetMetrics],
    masks: dict[str, frozenset[int]],
) -> DatasetRuntimeRegistry:
    runtimes = {}
    for name, dataset in config.dataset_training.items():
        learning = phase.learning.datasets.get(name) or DatasetLearningConfig()
        interface = config.interface(dataset.model_interface)
        objective_view = SelectedObjectiveConfig(
            interface=interface, learning=phase.learning
        )
        generation = None
        if (
            phase.learning.generation_steps is not None
            and name in phase.learning.datasets
        ):
            generation = GenerationRequest(
                steps=phase.learning.generation_steps,
                decoder_ids={
                    column: torch.tensor(
                        interface.target_decoder_ids[column], device=device
                    )
                    for column in interface.input_columns
                    if column in interface.target_decoder_ids
                },
            )
        objective = (
            CausalObjective(objective_view)
            if name not in phase.learning.datasets
            and objective_view.training_objective == "next_occurrence"
            else create_objective(objective_view)
        )
        tokens = 0
        augmented_prefix = False
        if interface.tokens_per_item > 1:
            from sequifier.model.horizontal import horizontal_layout

            layout = horizontal_layout(interface)
            assert layout is not None
            augmented_prefix = generation is None and augments_teacher_prefix(
                phase.augmentation, layout
            )
            length = interface.window_view.context_length
            slots = interface.backbone_length(length, layout.bert)
            passes = 1
            if generation is not None:
                passes = generation.steps * sum(
                    bool(group) for group in layout.target_groups
                )
            elif not layout.bert and (
                not layout.contiguous
                or augmented_prefix
                or objective.name in {"final_value", "next_occurrence"}
            ):
                passes = length - interface.decoder.support_length + 1
            tokens = slots * passes
            logger.info(
                f"{name} horizontal groups {layout.inputs}, {length} items, {slots} tokens per pass, "
                f"{tokens} tokens per sample with {objective.name} "
                f"{'generation' if generation else 'reconstruction' if layout.bert else 'teacher forcing'}"
            )
        runtimes[name] = DatasetRuntime(
            name=name,
            config=dataset,
            interface_name=dataset.model_interface,
            interface=interface,
            objective=objective,
            parts=parts[name],
            criteria=_criterion_modules(learning, interface, device),
            generation=generation,
            horizontal_tokens_per_sample=tokens,
            augmented_teacher_prefix=augmented_prefix,
            learning=learning,
            frozen_parameter_ids=masks[name],
            class_share_columns=config.run.logging.class_share_columns(
                dataset.model_interface
            ),
            metrics=metrics[name],
        )
    return DatasetRuntimeRegistry(runtimes)


def build_source_runtime(
    source: ResolvedTrainingSource,
    datasets: DatasetRuntimeRegistry,
    phase: CompiledSupervisedPhase,
) -> TrainingSourceRuntime:
    dataset = datasets.resolve(source.dataset)
    return TrainingSourceRuntime(source, dataset, source.parts, phase)


BatchItem = TypeVar("BatchItem")


class SourceScheduler:
    """Schedule source batches for a supervised phase, including exact resume."""

    @beartype
    def __init__(
        self,
        phase: CompiledSupervisedPhase,
        datasets: dict[str, ResolvedDatasetTrainingSpec],
    ) -> None:
        self.phase = phase
        self.sources = phase.sources
        dataset_names = list(dict.fromkeys(source.dataset for source in self.sources))
        self.selections = [
            (
                phase.index,
                index,
                dataset_names.index(source.dataset),
                -1
                if len(source.parts) != 1
                else list(datasets[source.dataset].parts).index(source.parts[0]),
                source.batches_per_selection,
            )
            for index, source in enumerate(self.sources)
        ]
        self.rng = random.Random(phase.seed)
        self.round_robin_cursor = 0
        self.epoch = 0
        self.consumed_by_source = [0 for _ in self.sources]
        self.exhausted_sources: set[int] = set()
        self.pending_source: int | None = None
        self.pending_batches = 0
        self.sequential_source = 0
        self.mix = ProportionalMix(phase) if phase.selection == "proportional" else None
        self.total_by_source = [0] * len(self.sources)
        self._streams: list[Iterator[RuntimeBatch]] | None = None

    def training_epoch(self, epoch: int, sources: Sequence[TrainingSourceRuntime]):
        """Open finite views per epoch and continuous views once per phase."""
        if self.mix is None:
            size = sum(source.num_batches() for source in sources)
            for source in sources:
                source.set_epoch(epoch, "training")
            streams = [source.iter_batches() for source in sources]
        else:
            size = self.mix.batches_per_epoch
            if self._streams is None:
                _, totals = self.mix.summary()
                self._streams = [
                    source.proportional_stream(consumed, planned)
                    for source, consumed, planned in zip(
                        sources, self.total_by_source, totals, strict=True
                    )
                ]
            streams = self._streams
        return size, self.iter_epoch(epoch, streams)

    def log_epoch(self, logger, committed: dict[str, Any]) -> None:
        """Report applied batches, excluding lookahead on an integration stop."""
        if self.mix is None:
            return
        summary = ", ".join(
            f"{ref.source}={count}"
            for ref, count in zip(self.sources, committed["consumed_by_source"])
        )
        logger.info(
            f"{self.phase.name} epoch {self.epoch} training batches by view: {summary}"
        )

    @beartype
    def state_dict(self) -> dict[str, Any]:
        state = {
            "rng_state": self.rng.getstate(),
            "round_robin_cursor": self.round_robin_cursor,
            "epoch": self.epoch,
            "consumed_by_source": list(self.consumed_by_source),
            "exhausted_sources": sorted(self.exhausted_sources),
            "pending_source": self.pending_source,
            "pending_batches": self.pending_batches,
            "sequential_source": self.sequential_source,
        }
        if self.mix is not None:
            state["total_by_source"] = list(self.total_by_source)
        return state

    @beartype
    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.rng.setstate(state["rng_state"])
        self.round_robin_cursor = int(state["round_robin_cursor"])
        self.epoch = int(state["epoch"])
        self.consumed_by_source = [int(value) for value in state["consumed_by_source"]]
        if len(self.consumed_by_source) != len(self.sources):
            raise InputError(
                f"Checkpoint has {len(self.consumed_by_source)} sources, phase requires {len(self.sources)}"
            )
        self.exhausted_sources = {int(value) for value in state["exhausted_sources"]}
        pending = state["pending_source"]
        self.pending_source = None if pending is None else int(pending)
        self.pending_batches = int(state["pending_batches"])
        self.sequential_source = int(state["sequential_source"])
        if self.mix is not None:
            self._streams = None
            self.total_by_source = list(state["total_by_source"])
            self._validate_mix_state()

    def _epoch_quotas(self) -> list[int]:
        """Recover the rounding balance from counts before the current epoch."""
        assert self.mix is not None
        prior = [
            total - used
            for total, used in zip(self.total_by_source, self.consumed_by_source)
        ]
        if (
            len(self.total_by_source) != len(self.sources)
            or any(total < 0 for total in prior)
            or sum(prior) != max(0, self.epoch - 1) * self.mix.batches_per_epoch
        ):
            raise InputError(f"{self.phase.name}: invalid proportional source totals")
        return self.mix.quotas(self.epoch, prior) if self.epoch else [0] * len(prior)

    def _validate_mix_state(self) -> None:
        assert self.mix is not None
        quotas = self._epoch_quotas()
        if any(
            not 0 <= used <= quota
            for used, quota in zip(self.consumed_by_source, quotas)
        ):
            raise InputError(f"{self.phase.name}: invalid proportional source position")
        index = self.pending_source
        if self.pending_batches and (
            index is None
            or not 0 <= index < len(quotas)
            or not 0 < self.pending_batches <= self.mix.limits[index]
            or self.consumed_by_source[index] + self.pending_batches > quotas[index]
        ):
            raise InputError(f"{self.phase.name}: invalid pending source selection")

    def _selections(self, active: list[int], choose_locally: bool):
        """Finish a restored selection before computing the next burst."""
        if self.pending_source is not None and self.pending_batches:
            yield self.pending_source, self.pending_batches
        if self.mix is not None:
            yield from self.mix.bursts(self._epoch_quotas(), self.consumed_by_source)
        else:
            while active:
                # Only rank zero advances the RNG or round-robin cursor.
                index = self._choose(active) if choose_locally else 0
                yield index, self.sources[index].batches_per_selection

    @beartype
    def _choose(self, active: list[int]) -> int:
        if self.phase.selection == "weighted_random":
            return self.rng.choices(
                active,
                weights=[self.sources[index].selection_weight for index in active],
                k=1,
            )[0]
        for _ in range(len(self.sources)):
            selected = self.round_robin_cursor % len(self.sources)
            self.round_robin_cursor += 1
            if selected in active:
                return selected
        raise RuntimeError("No active source remains")

    @beartype
    def iter_epoch(
        self,
        epoch: int,
        iterators: Sequence[Iterator[BatchItem]],
        *,
        synchronize: bool = True,
    ) -> Iterator[BatchItem]:
        """Consume fresh finite streams or already-positioned continuous streams."""
        if self.epoch != epoch:
            self.epoch = epoch
            self.consumed_by_source = [0 for _ in self.sources]
            self.exhausted_sources = set()
            self.pending_source = None
            self.pending_batches = 0
            self.sequential_source = 0
        elif self.mix is None:
            # Continuous views seek to the committed position when opened.
            for source_index, consumed in enumerate(self.consumed_by_source):
                for _ in range(consumed):
                    try:
                        next(iterators[source_index])
                    except StopIteration as exc:
                        raise RuntimeError(
                            "Saved source position exceeds the reconstructed loader"
                        ) from exc
        if self.phase.mode == "sequential":
            for source_index in range(self.sequential_source, len(self.sources)):
                self.sequential_source = source_index
                for batch in iterators[source_index]:
                    self.consumed_by_source[source_index] += 1
                    yield batch
                self.exhausted_sources.add(source_index)
                self.sequential_source = source_index + 1
            return

        active = [
            index
            for index in range(len(iterators))
            if index not in self.exhausted_sources
        ]
        distributed = synchronize and dist.is_initialized()
        choose_locally = not distributed or dist.get_rank() == 0
        for selected, count in self._selections(active, choose_locally):
            if distributed and not self.pending_batches:
                from sequifier.training.distributed import broadcast_source_selection

                expected = (*self.selections[selected][:4], count)
                record = broadcast_source_selection(
                    expected if choose_locally else None
                )
                selected, count = record[1], record[4]
                # All ranks know the exact proportional schedule, including
                # clipped bursts. For finite views rank zero chooses the source.
                if selected not in active or record != (
                    expected if self.mix else self.selections[selected]
                ):
                    raise RuntimeError(
                        "Distributed source selection does not match the active phase/source state"
                    )
            self.pending_source = selected
            self.pending_batches = count
            iterator = iterators[selected]
            while self.pending_batches > 0:
                try:
                    batch = next(iterator)
                except StopIteration as exc:
                    if self.mix is not None:
                        raise RuntimeError(
                            f"{self.phase.name}: {self.sources[selected].source} "
                            "ended before reaching its quota"
                        ) from exc
                    active.remove(selected)
                    self.exhausted_sources.add(selected)
                    self.pending_batches = 0
                    break
                self.consumed_by_source[selected] += 1
                if self.mix is not None:
                    self.total_by_source[selected] += 1
                self.pending_batches -= 1
                yield batch
            self.pending_source = None


def validate_phase_learning(config, plan: SupervisedRunPlan, device):
    """Check constructors before training and keep inactive phases off the device."""
    for view in plan.phases:
        for name, learning in view.learning.datasets.items():
            interface = config.interface(config.dataset_training[name].model_interface)
            _criterion_modules(learning, interface, device)
