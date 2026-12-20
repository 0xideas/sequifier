"""Resolve the common authored plan into model, dataset and task contracts."""

from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path

from sequifier.config.identifiers import dataset_identifier
from sequifier.config.metadata import (
    DatasetMetadata,
    indexed_reference,
    load_dataset_metadata,
)
from sequifier.config.naming import resolve_run_seed
from sequifier.config.ownership import OfflineExecution, SupervisedExecution
from sequifier.config.policy_plan import OnlinePhaseConfig
from sequifier.config.policy_train_config import (
    PartitionView,
    PolicyDataSettings,
    SequenceSourceConfig,
)
from sequifier.config.run_capabilities import training_run_mode
from sequifier.config.sources import SourceReference, TrainingSourceSpecModel
from sequifier.config.train_config import (
    DatasetPartSpecModel,
    DatasetView,
    IndexedSource,
    OwnedModelSpec,
    PreferencePartSpecModel,
    ResolvedInterfaceStorage,
    ResolvedSequifierConfig,
    ResolvedTrainingSource,
    RolloutPhaseSource,
    SequencePartSpecModel,
    SequifierConfig,
    _assert_compatible,
    _part_features,
    _resolve_interface,
    resolve_phases,
    resolve_supervised_datasets,
    validate_training_contract,
)
from sequifier.diagnostics import InputError, brief
from sequifier.helpers import (
    ModelWindowView,
    derive_target_column_types,
    normalize_path,
)
from sequifier.io.indexed_sequences import IndexedView, is_indexed_view
from sequifier.model.execution_options import ModelExecutionOptions
from sequifier.objectives import target_offset_for_objective
from sequifier.planning.artifacts import ProjectFiles
from sequifier.planning.settings import portable_settings


def _normalization(config, name):
    if config.model and name in config.model.interfaces:
        return config.model.interfaces[name].input_contract.normalization
    return None


@dataclass(frozen=True)
class TrainingPart:
    spec: (
        DatasetPartSpecModel
        | IndexedSource
        | SequencePartSpecModel
        | PreferencePartSpecModel
    )
    interface: str
    metadata: DatasetMetadata | None
    metadata_path: Path | None
    indexed: IndexedView | None
    split: str | None = None


def _view_members(dataset, name, view):
    parts = view.parts or list(dataset.sources)
    for part in parts:
        yield (name if len(parts) == 1 else f"{name}__{part}"), part


def _scheduled_dataset(dataset, views_used, physical_parts):
    """Project a deferred dataset onto the views and physical parts used now."""
    if views_used and (dataset.uses_metadata_views or dataset.partition):
        # Implicit split views and generated partitions require the whole corpus.
        return dataset
    if not any(isinstance(s, RolloutPhaseSource) for s in dataset.sources.values()):
        return dataset
    parts = set(physical_parts)
    views = {}
    for name, view in dataset.views.items():
        for member, physical in _view_members(dataset, name, view):
            if name in views_used:
                views[name] = view
                parts.add(physical)
            elif member in views_used or (
                member in physical_parts
                and member == physical
                and not dataset.partition
            ):
                views[member] = DatasetView(parts=[physical], split=view.split)
                parts.add(physical)
    if not parts:
        raise InputError(f"Unknown dataset view in {brief(sorted(views_used))}")
    return dataset.model_copy(
        update={
            "views": views,
            "sources": {
                key: value for key, value in dataset.sources.items() if key in parts
            },
        }
    )


def preference_manifest_paths(dataset, ref):
    """Include every manifest that can affect the requested pair partition."""
    view = dataset.views.get(ref.part)
    if view is None:
        raise ValueError(f"{ref.source}: expected a preference view")
    keys = dataset.sources if dataset.partition or not view.parts else view.parts
    for key in keys:
        source = dataset.sources[key]
        if not isinstance(source, PreferencePartSpecModel):
            raise ValueError(f"{ref.source}: DPO requires a preferences source")
        yield source.manifest_path


def _active_datasets(config, phases, root, prepared_inputs):
    """Include scheduled views and the episode datasets addressed by DPO spans."""
    references = defaultdict(set)
    physical = defaultdict(set)
    for phase in phases:
        for ref in phase.data_sources:
            references[ref.dataset].add(ref.part)
            if phase.source_kind != "preference":
                continue
            dataset = config.datasets[ref.dataset]
            for manifest in preference_manifest_paths(dataset, ref):
                path = str((root / manifest).absolute())
                for pair in prepared_inputs.preference_pairs(path):
                    for span in (pair.chosen, pair.rejected):
                        name, _, part = span.source.partition(".")
                        if (
                            name in config.datasets
                            and part in config.datasets[name].sources
                        ):
                            physical[name].add(part)
                        else:
                            references[name].add(part)
    return {
        name: _scheduled_dataset(dataset, references[name], physical[name])
        for name, dataset in config.datasets.items()
        if name in references or name in physical
    }


class TrainingSources:
    """Resolve named parts and share their metadata throughout compilation."""

    def __init__(self, config, root, supplied):
        self.root = root
        self.project_root = config.run.project_root
        self.datasets = config.datasets
        self.parts = {}
        self.partitions = {}
        self.physical = {}
        self.preference_consumers = set()
        self.view_parts = {}
        self.members = {}
        self._views = {}
        self._metadata = {}
        for name, dataset in self.datasets.items():
            for part, spec in dataset.sources.items():
                ref = f"{name}.{part}"
                metadata = path = indexed = None
                if isinstance(spec, IndexedSource):
                    indexed = self.indexed_view(spec.path)
                    path = indexed.metadata_path
                    metadata = indexed.metadata()
                elif (
                    isinstance(spec, SequencePartSpecModel)
                    and spec.format in {"auto", "prepared"}
                    and len(spec.paths) == 1
                    and is_indexed_view(root / spec.paths[0])
                ):
                    indexed = self.indexed_view(spec.paths[0])
                    path = indexed.metadata_path
                    if (
                        spec.metadata_config_path
                        and (root / spec.metadata_config_path).absolute()
                        != path.absolute()
                    ):
                        raise ValueError(
                            "Indexed sources resolve metadata from the view"
                        )
                    metadata = indexed.metadata()
                elif (
                    isinstance(spec, (DatasetPartSpecModel, SequencePartSpecModel))
                    and spec.metadata_config_path
                ):
                    path = root / spec.metadata_config_path
                    metadata = (
                        supplied[ref]
                        if supplied is not None and ref in supplied
                        else self.read_metadata(path)
                    )
                self.physical[ref] = TrainingPart(
                    spec, dataset.model_interface, metadata, path, indexed
                )
            if dataset.uses_metadata_views:
                metadata = [
                    self.physical[f"{name}.{key}"].metadata for key in dataset.sources
                ]
                first, *rest = metadata
                dataset.views = {
                    dataset_identifier(split, "Dataset view"): DatasetView(split=split)
                    for split in first.split_names
                    if all(split in item.split_names for item in rest)
                }
                if not dataset.views:
                    raise ValueError(
                        f"{name}: sources have no common named split; declare explicit views"
                    )
            self.view_parts[name] = {}
            for view_name, view in dataset.views.items():
                members = []
                for part_name, key in _view_members(dataset, view_name, view):
                    if part_name in self.view_parts[name]:
                        raise ValueError(
                            f"{name}: ambiguous expanded view name {part_name!r}"
                        )
                    ref = f"{name}.{part_name}"
                    physical = f"{name}.{key}"
                    if ref in self.physical and ref != physical:
                        raise ValueError(
                            f"{ref}: view name conflicts with another physical source"
                        )
                    record = self.physical[physical]
                    self.parts[ref] = TrainingPart(
                        record.spec,
                        record.interface,
                        record.metadata,
                        record.metadata_path,
                        record.indexed,
                        view.split,
                    )
                    self.view_parts[name][part_name] = record.spec
                    if dataset.partition:
                        if view.split != "train" and view.split != "validation":
                            raise ValueError(
                                f"{ref}: generated partitions expose train and validation"
                            )
                        self.partitions[ref] = PartitionView(
                            sources=[
                                f"{name}.{part}" for part in sorted(dataset.sources)
                            ],
                            part=physical,
                            split=view.split,
                            validation_fraction=dataset.partition.validation_fraction,
                        )
                    members.append(part_name)
                self.members[f"{name}.{view_name}"] = tuple(members)

    def split_path(self, ref, *, required=True):
        part = self.parts[ref]
        if part.indexed is not None:
            return str(part.indexed.path)
        if part.metadata is None:
            return None
        index = part.metadata.named_split_index(part.split)
        if index >= len(part.metadata.split_paths):
            return None
        path = normalize_path(part.metadata.split_paths[index], self.project_root)
        if not indexed_reference(path)[0].exists():
            if required:
                raise ValueError(f"Dataset view {ref}: path {path!r} does not exist")
            return None
        return path

    def indexed_view(self, path):
        path = (self.root / path).absolute()
        if path not in self._views:
            view = IndexedView.load(path)
            if view.view["view"] == "predict":
                raise ValueError(
                    f"{path}: training requires a split with recorded membership"
                )
            view.validate_resources()
            self._views[path] = view
        return self._views[path]

    def read_metadata(self, path):
        path = (self.root / path).absolute()
        if path not in self._metadata:
            self._metadata[path] = load_dataset_metadata(str(path))
        return self._metadata[path]

    def interface_parts(self, episode_sources):
        # Preference spans can also select physical sources outside the named views.
        for ref in dict.fromkeys([*self.parts, *episode_sources]):
            yield ref, self.parts.get(ref) or self.physical[ref]

        # Encoded observations must agree with the actor scoring the pair.
        for ref, actor in sorted(self.preference_consumers):
            source = episode_sources[ref]
            if source.view is not None or source.declaration.encoding == "model":
                part = self.parts.get(ref) or self.physical[ref]
                yield ref, replace(part, interface=actor)

    def interface_metadata(self, config, declarations, episode_sources):
        """Check feature semantics once across every source of each model interface."""
        metadata = dict(declarations)
        signatures = {}

        def signature(value, spec, require_table):
            features = _part_features(value, spec, require_static_table=require_table)
            return {
                **features.signature(),
                **value.raw_input_contract(features.column_data_types),
            }

        episode_datasets = {ref.partition(".")[0] for ref in episode_sources}
        for ref, part in self.interface_parts(episode_sources):
            value = part.metadata
            if value is None:
                continue
            name = part.interface
            spec = config.model.interfaces[name]
            if ref.partition(".")[0] in episode_datasets:
                overrides = (
                    part.spec.action_columns
                    if isinstance(part.spec, SequencePartSpecModel)
                    else None
                )
                value = value.for_policy_targets(spec.feature_selection, overrides)
            prepared = isinstance(part.spec, (DatasetPartSpecModel, IndexedSource))
            try:
                actual = signature(value, spec, prepared)
                if name in declarations and name not in signatures:
                    signatures[name] = signature(declarations[name], spec, False)
            except ValueError as error:
                raise ValueError(f"{ref}: {error}") from error
            if name in signatures:
                _assert_compatible(signatures[name], actual, ref)
            else:
                signatures[name] = actual
            metadata.setdefault(name, value)
        return metadata

    def part_names(self, ref: SourceReference) -> tuple[str, ...]:
        # Selecting an expanded member alongside its parent would reuse its loader.
        if ref.source not in self.members:
            raise ValueError(f"Unknown dataset view {ref.source!r}")
        return self.members[ref.source]

    def expand(self, refs):
        for ref in refs:
            for part in self.part_names(ref):
                yield ref.model_copy(update={"source": f"{ref.dataset}.{part}"})

    def supervised_source(
        self, ref: TrainingSourceSpecModel, accumulation_batches: int = 1
    ) -> ResolvedTrainingSource:
        return ResolvedTrainingSource(
            source=ref.source,
            parts=self.part_names(ref),
            selection_weight=ref.selection_weight or 1.0,
            batches_per_selection=ref.batches_per_selection or accumulation_batches,
        )

    def validate_policy_holdout(self, phase, sources):
        for ref in phase.data_sources.evaluation:
            if ref.source in self.partitions:
                continue  # Generated views are checked after partition selection.
            view = sources[ref.source].view
            if view is not None and view.is_fitting_split:
                raise ValueError(
                    f"{phase.name}: the frozen metadata was fitted on held-out {ref.source}"
                )

    def policy_sources(self, phases, prepared_inputs):
        sequences, preferences = {}, {}
        episode_names = set()
        manifest_names = set()
        for phase in phases:
            refs = phase.data_sources
            if phase.algorithm == "supervised" or refs.kind == "none":
                continue
            names = manifest_names if refs.kind == "preference" else episode_names
            for ref in self.expand(refs):
                names.add(ref.source)
                if partition := self.partitions.get(ref.source):
                    names.update(partition.sources)

        records = self.physical | self.parts
        for ref in sorted(manifest_names):
            part = records[ref].spec
            if not isinstance(part, PreferencePartSpecModel):
                raise ValueError(f"{ref}: DPO requires a preferences source")
            path = str((self.root / part.manifest_path).absolute())
            actor = records[ref].interface
            preferences[ref] = path
            for pair in prepared_inputs.preference_pairs(path):
                for span in (pair.chosen, pair.rejected):
                    if span.source not in records or (
                        span.source in self.partitions
                        and span.source not in self.physical
                    ):
                        raise ValueError(
                            f"Preference span must select a physical episode source or recorded split: {span.source}"
                        )
                    episode_names.add(span.source)
                    if records[span.source].interface != actor:
                        self.preference_consumers.add((span.source, actor))

        for ref in sorted(episode_names):
            record = records[ref]
            part = record.spec
            if isinstance(part, PreferencePartSpecModel):
                raise ValueError(f"{ref}: expected an episode source")
            if isinstance(part, SequencePartSpecModel):
                source = SequenceSourceConfig.model_validate(
                    part.model_dump(exclude={"type"})
                )
                if record.indexed is not None:
                    source = source.model_copy(
                        update={
                            "format": "prepared",
                            "metadata_config_path": str(record.indexed.metadata_path),
                        }
                    )
            elif (view := record.indexed) is not None:
                source = SequenceSourceConfig(
                    paths=[str(view.path)],
                    metadata_config_path=str(view.metadata_path),
                    format="prepared",
                    encoding="model",
                )
            elif record.split is None:
                raise ValueError(f"{ref}: prepared episodes require a recorded split")
            else:
                source = SequenceSourceConfig(
                    metadata_config_path=part.metadata_config_path,
                    split=record.split,
                    format="prepared",
                    encoding="model",
                )
            sequences[ref] = source
        return sequences, preferences


def _resolve_phase_sources(parts, phase, sequences, preferences):
    """Expand named sources for both metadata fitting and final run resolution."""
    refs = phase.data_sources
    if refs.kind == "none":
        return
    available = preferences if refs.kind == "preference" else sequences

    def expand(selected):
        expanded = list(parts.expand(selected))
        if not expanded or any(ref.source not in available for ref in expanded):
            raise ValueError(f"{phase.name}: select {refs.kind} parts")
        return expanded

    phase.sources = expand(refs.training)
    if phase.evaluation is not None:
        phase.evaluation.sources = expand(refs.evaluation)


def dataset_interface_name(dataset, interfaces):
    if dataset.model_interface is not None:
        return dataset.model_interface
    if len(interfaces) != 1:
        raise ValueError("dataset model_interface is required when ambiguous")
    return next(iter(interfaces))


def phase_interface(config, phase, *, interfaces=None):
    if interfaces is None:
        interfaces = config.model.interfaces
    names = {
        dataset_interface_name(config.datasets[ref.dataset], interfaces)
        for ref in phase.data_sources
    }
    explicit = phase.model_interface if phase.algorithm != "supervised" else None
    if explicit is not None:
        names.add(explicit)
    if not names:
        names = set(config.policy_bindings) or set(interfaces)
    if len(names) != 1 or None in names:
        raise ValueError(f"phases.{phase.name}: select one model_interface")
    name = next(iter(names))
    if name not in interfaces:
        raise ValueError(f"unknown model interface {name!r}")
    return name


def _inferred_metadata(config, name, binding, settings):
    """Identity numeric inputs and explicitly declared categorical action codecs."""
    interface = config.model.interfaces[name]
    static = (
        interface.static_conditioning.columns if interface.static_conditioning else []
    )
    inputs = set(interface.input_columns + static)
    columns = inputs | set(interface.target_columns)
    types = dict.fromkeys(columns, "Float32")
    maps = binding.categorical_id_maps()
    cardinality = interface.input_contract.cardinality_rules
    eligible = inputs - set(binding.actions) - set(binding.feedback)
    if binding.return_conditioned:
        eligible.discard("__policy_return")
    if invalid := cardinality.keys() - eligible:
        raise InputError(
            f"{name}: cardinality_config requires observation or static features: {brief(sorted(invalid))}"
        )
    types.update(dict.fromkeys(maps.keys() | cardinality.keys(), "Int64"))
    counts = {column: max(mapping.values()) + 1 for column, mapping in maps.items()}
    normalization = _normalization(config, name)
    statistics = (
        normalization.statistics
        if normalization and normalization.source == "statistics"
        else {}
    )
    return DatasetMetadata.model_validate(
        dict(
            window_length=settings.context_length + max(1, settings.target_offset),
            column_data_types=types,
            cardinality_config=cardinality,
            feedback_initial_values=binding.feedback_initial_values,
            static_columns=static,
            n_classes=counts,
            id_maps=maps,
            categorical_label_types={
                column: type(
                    binding.actions[
                        binding.previous_action_inputs.get(column, column)
                    ].values[0]
                ).__name__
                for column in maps
            },
            selected_columns_statistics={
                column: statistics.get(column, {"mean": 0.0, "std": 1.0})
                for column in columns
                if column not in counts
                and column not in cardinality
                and (
                    normalization is not None
                    or column not in inputs
                    or column in binding.feedback
                )
            },
        )
    )


def _history_initialized_metadata(config, name, binding, source, storage, settings):
    """Resolve new targets while sourcing observation preprocessing from the artifact."""
    metadata = _inferred_metadata(config, name, binding, settings)
    static = source.static_conditioning
    inputs = set(source.input_columns + (static.columns if static else []))
    targets = set(config.model.interfaces[name].target_columns)
    for key, values, original in (
        ("column_data_types", metadata.column_data_types, source.column_data_types),
        ("n_classes", metadata.n_classes, source.n_classes),
        ("id_maps", metadata.id_maps, source.id_maps),
        (
            "discretization_config",
            metadata.discretization_config,
            source.discretization_config,
        ),
        (
            "categorical_label_types",
            metadata.categorical_label_types,
            source.categorical_label_types,
        ),
        (
            "selected_columns_statistics",
            metadata.selected_columns_statistics,
            source.selected_columns_statistics,
        ),
    ):
        for column in inputs:
            if column in targets and column in values and column in original:
                if (
                    key != "selected_columns_statistics"
                    and values[column] != original[column]
                ):
                    raise ValueError(
                        f"history transfer differs at {name}.{key}.{column}"
                    )
            values.pop(column, None)
            if column in original:
                values[column] = original[column]
    return metadata.model_copy(
        update={
            **storage.raw_input_contract(inputs),
            "static_columns": static.columns if static else [],
            "static_features_path": storage.static_features_path,
            "image_sources": source.image_sources,
            "preconditioning_image": source.preconditioning_image,
            "special_token_ids": source.special_token_ids,
            "depth_layouts": source.depth_layouts,
            "tensor_payload_kind": storage.tensor_payload_kind,
            "tensor_payload_version": storage.tensor_payload_version,
            "normalize_real_columns": source.normalize_real_columns,
        }
    )


def _fit_input_metadata(
    config,
    name,
    binding,
    metadata,
    data_settings,
    prepared_inputs,
    settings,
):
    """Fit missing raw codecs/moments on the same episode-safe training split."""
    from sequifier.config.policy_inputs import PolicyFittingSpec

    phase = next(
        (
            phase
            for phase in config.ordered_phases
            if phase.algorithm != "supervised" and phase.model_interface == name
        ),
        None,
    )
    if phase is None or phase.source_kind == "none":
        missing = metadata.cardinality_config.keys() - metadata.id_maps.keys()
        if missing:
            raise InputError(
                f"{name}: fitting cardinality_config for {brief(sorted(missing))} requires "
                "an offline first phase or a frozen input vocabulary"
            )
        return metadata
    interface = config.model.interfaces[name]
    normalization = _normalization(config, name)
    static = (
        interface.static_conditioning.columns if interface.static_conditioning else []
    )
    provisional = PolicyFittingSpec.from_metadata(
        name,
        interface.input_columns,
        static,
        binding,
        metadata,
        settings.context_length,
    )
    observations, categorical = (
        provisional.observation_columns,
        provisional.categorical_columns,
    )
    missing_codecs = set(categorical) - metadata.n_classes.keys()
    missing_statistics = (
        set(observations + static)
        - set(categorical)
        - metadata.selected_columns_statistics.keys()
    )
    if not missing_codecs and (not missing_statistics or normalization is not None):
        return metadata
    if phase.source_kind == "sequence" and any(
        data_settings.sources[ref.source].format == "prepared"
        for ref in phase.data_sources
    ):
        return metadata  # Recorded preprocessing is authoritative.
    inputs = prepared_inputs.resolve(data_settings)
    inputs.dependencies.revalidate()
    from sequifier.io.episode_features import EpisodeFeatures

    with prepared_inputs.fitting_phase(
        data_settings, phase, provisional, inputs
    ) as data:
        fitting = data.fitting_dataset()
        fitted = fitting.fit_categorical_config()
        values = metadata.model_dump()
        values["n_classes"].update(fitted.categorical_n_classes)
        values["id_maps"].update(fitted.id_maps)
        values["categorical_label_types"].update(fitted.categorical_label_types)
        if (
            normalization is None
            and not metadata.depth_layouts
            and not metadata.image_sources
        ):
            features = EpisodeFeatures(fitting.episodes, fitted, fitting.lengths)
            features.validate_features()
            for column, statistics in features.normalization_statistics().items():
                values["selected_columns_statistics"].setdefault(column, statistics)
    return DatasetMetadata.model_validate(values)


def initialization_model_config(path: Path):
    from sequifier.artifacts.model_artifact import read_execution_artifact

    return read_execution_artifact(path).model_config.values


def resolve_execution_settings(
    config: SequifierConfig,
    load_model_config=initialization_model_config,
    *,
    phase_handoff=False,
):
    """Resolve the model and execution defaults before opening any datasets."""
    from sequifier.artifacts.model_config import restore_model_execution

    model = config.model
    values = model.execution.model_dump(exclude_unset=True) if model else {}
    if prediction_view := values.pop("prediction_view", None):
        values["training_objective"] = prediction_view
    execution = config.run.execution
    precision = execution.precision
    supervised_execution = execution.supervised or SupervisedExecution()
    dtypes = precision.layer_type_dtypes
    max_concat = supervised_execution.max_concat_tensors
    source = None
    history_only = config.actor_initialization == "history_only"
    if config.initialize_from:
        path = (Path(config.run.project_root) / config.initialize_from).absolute()
        source = restore_model_execution(load_model_config(path))
        if model is not None and not history_only:
            from sequifier.artifacts.model_config import extend_prediction_distributions

            extend_prediction_distributions(source, model)
        if not history_only:
            model = OwnedModelSpec.from_execution(source, model)
        incoming = source.options
        for field, actual in (
            ("context_length", incoming.context_length),
            ("training_objective", incoming.training_objective),
            ("target_offset", incoming.target_offset),
            ("forward_attention", incoming.forward_attention),
        ):
            if (
                history_only
                and field in {"training_objective", "target_offset"}
                and field in values
            ):
                continue
            if field in values and values[field] != actual:
                raise ValueError(
                    f"model.execution.{field} differs from initialize_from"
                )
            values[field] = actual
        source_dtypes = source.options.layer_type_dtypes
        if (
            not phase_handoff
            and "layer_type_dtypes" in precision.model_fields_set
            and dtypes != source_dtypes
        ):
            raise ValueError(
                "run.execution.precision.layer_type_dtypes differs from initialize_from"
            )
        if not phase_handoff or "layer_type_dtypes" not in precision.model_fields_set:
            dtypes = source_dtypes
        if "max_concat_tensors" not in supervised_execution.model_fields_set:
            max_concat = source.options.max_concat_tensors
    assert model is not None
    assert model.backbone is not None
    if values.get("training_objective") is None:
        values["training_objective"] = config.default_prediction_view
    if values.get("context_length") is None:
        capacity = model.backbone.architecture.max_context_length
        bert = values["training_objective"] == "bert"
        values["context_length"] = min(
            (
                (capacity - route.backbone_length(0, bert)) // route.tokens_per_item
                for route in model.interfaces.values()
            ),
            default=capacity,
        )
    if values["training_objective"] == "bert" and "target_offset" not in values:
        values["target_offset"] = 0
    precision.layer_type_dtypes = dtypes
    supervised_execution.max_concat_tensors = max_concat
    training = ModelExecutionOptions(
        **values, layer_type_dtypes=dtypes, max_concat_tensors=max_concat
    )
    if execution.distribution_settings.strategy == "fsdp" and dtypes is not None:
        raise ValueError("FSDP does not support manual layer pre-casting")
    validate_training_contract(config.run, model, config.ordered_phases, training)
    return model, training, source


def resolve_training_run(
    authored: SequifierConfig,
    *,
    metadata_by_part: dict[str, DatasetMetadata] | None = None,
    loaded_metadata: dict[str, DatasetMetadata] | None = None,
    phase_handoff=False,
) -> ResolvedSequifierConfig:
    """Compile the authored run into the records consumed by both runners."""
    from sequifier.model.execution import ModelExecution
    from sequifier.model.history_transfer import validate_history_transfer
    from sequifier.rl.prepared_inputs import PreparedTrainingInputs
    from sequifier.training.rollout_sources import plan_rollouts

    config = authored.model_copy(deep=True)
    deferred = plan_rollouts(config)
    if deferred is not None:
        prefix = config.model_copy(deep=True, update={"plan": config.plan[:deferred]})
        supervised = [p for p in authored.ordered_phases if p.algorithm == "supervised"]
        if (
            supervised
            and prefix.model
            and not prefix.initialize_from
            and prefix.model.execution.prediction_view is None
        ):
            prefix.model.execution = type(prefix.model.execution).model_validate(
                {
                    **prefix.model.execution.model_dump(exclude_unset=True),
                    "prediction_view": supervised[-1].learning.objective_name("causal"),
                }
            )
        resolved = resolve_training_run(
            prefix,
            metadata_by_part=metadata_by_part,
            loaded_metadata=loaded_metadata,
            phase_handoff=phase_handoff,
        )
        resolved._rollout_plan = config
        resolved.run_mode = "coordinated"
        if authored.run.reproducibility.seed == "random":
            resolved._random_seed_inputs = (authored, metadata_by_part)
        return resolved

    prepared_inputs = PreparedTrainingInputs(authored.run.project_root)
    config.run.recovery.resume.policy = config.run.effective_resume_policy()
    phases = config.ordered_phases
    supervised = [phase for phase in phases if phase.algorithm == "supervised"]
    has_policy = len(supervised) != len(phases)
    resources = config.run.execution
    if supervised and resources.supervised is None:
        resources.supervised = SupervisedExecution(
            distribution=resources.distribution_settings
        )
    offline = any(
        p.algorithm != "supervised" and p.source_kind != "none" for p in phases
    )
    if offline and resources.offline is None:
        resources.offline = OfflineExecution()
    seed = config.run.reproducibility.seed
    if seed == "random":
        from sequifier.artifacts.run_checkpoint import read_resume_seed

        saved_seed = read_resume_seed(config.run)
        seed = resolve_run_seed(seed) if saved_seed is None else saved_seed
        config.run.reproducibility.seed = seed
    needs_policy_contracts = has_policy or bool(
        config.policy_bindings or config.initialize_from
    )
    supervised_names = {
        ref.dataset for phase in supervised for ref in phase.data_sources
    }
    if (
        len(supervised_names) > 1
        and config.run.execution.supervised_settings.distribution.strategy == "fsdp"
    ):
        raise ValueError("Multi-dataset training does not support FSDP")
    root = Path(config.run.project_root).absolute()
    config.datasets = _active_datasets(config, phases, root, prepared_inputs)
    if needs_policy_contracts:
        config.run.project_root = str(root)
    if config.initialize_from:
        config.initialize_from = str((root / config.initialize_from).absolute())
    config.model, training, source = resolve_execution_settings(
        config, phase_handoff=phase_handoff
    )
    history_only = config.actor_initialization == "history_only"
    for dataset_name, dataset in config.datasets.items():
        dataset.model_interface = dataset_interface_name(
            dataset, config.model.interfaces
        )
        if dataset.model_interface not in config.model.interfaces:
            raise ValueError(
                f"Dataset {dataset_name!r} references unknown model interface "
                f"{dataset.model_interface!r}."
            )
        interface_name = dataset.model_interface
        binding = config.policy_bindings.get(interface_name)
        if binding is None and source is not None and not history_only:
            binding = source.interface(interface_name).policy
        dataset.validate_policy_units(binding)
        if binding is not None and metadata_by_part is not None:
            from sequifier.config.column_names import normalize_column_dtypes

            interface = config.model.interfaces[interface_name]
            columns = set(interface.feature_selection.columns)
            for part in dataset.sources:
                metadata = metadata_by_part.get(f"{dataset_name}.{part}")
                if metadata is not None:
                    normalize_column_dtypes(
                        {
                            name: dtype
                            for name, dtype in metadata.column_data_types.items()
                            if name in columns
                        }
                    )

    sources = TrainingSources(config, root, metadata_by_part)
    metadata_paths = {
        name: str(root / path)
        for name, spec in config.model.interfaces.items()
        if (path := spec.input_contract.metadata_config_path)
    }
    declarations = {}
    for name, path in metadata_paths.items():
        declared = sources.read_metadata(path)
        if name in config.policy_bindings:
            declared = declared.for_policy_targets(
                config.model.interfaces[name].feature_selection
            )
        declarations[name] = declared
    if loaded_metadata is not None:
        loaded_metadata.update(
            {
                ref: part.metadata
                for ref, part in sources.physical.items()
                if part.metadata is not None
            }
        )

    sequences, preferences = (
        sources.policy_sources(phases, prepared_inputs) if has_policy else ({}, {})
    )
    from sequifier.io.output_paths import rollout_directory

    rollout_root = rollout_directory(config.run)
    policy_data = PolicyDataSettings(
        project_root=str(root),
        sources=sequences,
        preferences=preferences,
        partitions=sources.partitions,
        seed=seed,
        episode_cache_size=(
            config.run.execution.offline or OfflineExecution()
        ).episode_cache_size,
    )
    episode_sources = prepared_inputs.resolve(policy_data).sources if sequences else {}
    for phase in phases:
        if phase.algorithm == "supervised":
            continue
        phase.optimization = phase.optimization_configs()
        phase.model_interface = phase_interface(config, phase)
        _resolve_phase_sources(sources, phase, sequences, preferences)
        if phase.source_kind == "sequence":
            sources.validate_policy_holdout(phase, episode_sources)
        if isinstance(phase, OnlinePhaseConfig):
            for settings in (phase.collection, phase.evaluation):
                if settings is None:
                    continue
                name = settings.environment
                if isinstance(name, str):
                    settings.environment = config.environments[name]
        reference = phase.reference_config
        if reference and reference.path:
            reference.path = str((root / reference.path).absolute())

    from sequifier.runtime.plan import validate_continuation

    for index, phase in enumerate(phases):
        validate_continuation(
            phases[index - 1] if index else None, phase, resolved=True
        )

    resolved_phases = resolve_phases(phases, sources, seed=seed)

    metadata = sources.interface_metadata(config, declarations, episode_sources)
    window_view = ModelWindowView(
        context_length=training.context_length,
        objective=training.training_objective,
        target_offset=target_offset_for_objective(
            training.training_objective, training.target_offset
        ),
    )
    datasets, dataset_inputs = resolve_supervised_datasets(
        config,
        sources,
        resolved_phases,
        supervised_names,
        window_view,
        declarations,
        metadata_from_file=metadata_by_part is None,
    )
    # A head has one output space across datasets and phases. Learning config
    # validation checks all active losses against this or the inherited link.
    prediction_links = defaultdict(dict)
    for phase in supervised:
        for name, learning in phase.learning.datasets.items():
            route = datasets[name].model_interface
            for target, loss in learning.losses.items():
                if loss.weight and (link := loss.prediction_link):
                    prediction_links[route].setdefault(target, link)
    # As with supervised datasets, select the first active view in declaration
    # order. A separate input contract supplies transforms, not split locations.
    policy_views = {}
    for ref, part in sources.interface_parts(episode_sources):
        episode = episode_sources.get(ref)
        if episode is not None and episode.view is not None:
            policy_views.setdefault(part.interface, episode.view)

    project = ProjectFiles(root)
    interfaces = {}
    storage = {}
    first_phase = phases[0]
    history_interface = (
        first_phase.model_interface
        if history_only and first_phase.algorithm != "supervised"
        else None
    )
    if history_only:
        assert source is not None
        if history_interface not in source.interfaces:
            raise ValueError(
                f"history transfer requires interface {history_interface!r}"
            )
    interface_order = dict.fromkeys(
        config.model.interfaces
        if needs_policy_contracts
        else [*dataset_inputs, *config.model.interfaces]
    )
    for name in interface_order:
        spec = config.model.interfaces[name]
        dataset_metadata, dataset_storage = dataset_inputs.get(name, (None, None))
        if dataset_storage is None and name in policy_views:
            indexed = policy_views[name]
            recorded = indexed.metadata()
            if window_view.objective == "policy" and recorded.max_target_offset == 0:
                # The episode supplies the action separately from the history.
                layout = replace(
                    recorded.storage_layout,
                    window_length=max(
                        recorded.window_length, window_view.context_length
                    ),
                )
            else:
                layout = indexed.layout(window_view)
            dataset_storage = ResolvedInterfaceStorage.from_metadata(recorded, layout)
        value = (
            metadata.get(name)
            if needs_policy_contracts
            else dataset_metadata or metadata.get(name)
        )
        binding = config.policy_bindings.get(name)
        if source is not None and not history_only:
            interface = source.interface(name)
            source_storage = source.interface_storage[name]
            if value is not None:
                features = _part_features(value, spec, require_static_table=False)
                _assert_compatible(interface.signature(), features.signature(), name)
                target_types = derive_target_column_types(
                    interface.target_columns, features.column_data_types
                )
                _assert_compatible(interface.target_column_types, target_types, name)
                columns = interface.column_data_types
                _assert_compatible(
                    source_storage.raw_input_contract(columns),
                    value.raw_input_contract(columns),
                    name,
                )
            # Keep the fitted transforms, but publish the current dataset's splits.
            selected_storage = dataset_storage or source_storage
        else:
            if name == history_interface and value is None:
                assert source is not None
                if binding is None:
                    raise ValueError(f"{name}: history_only requires a policy binding")
                value = _history_initialized_metadata(
                    config,
                    name,
                    binding,
                    source.interface(name),
                    source.interface_storage[name],
                    training,
                )
            if value is None:
                if binding is None:
                    raise ValueError(f"{name}: model interface requires metadata")
                value = _inferred_metadata(config, name, binding, training)
            if binding is not None and name != history_interface:
                value = _fit_input_metadata(
                    config,
                    name,
                    binding,
                    value,
                    policy_data,
                    prepared_inputs,
                    training,
                )
            interface = _resolve_interface(
                name, spec, value, window_view, prediction_links=prediction_links[name]
            )
            selected_storage = (
                dataset_storage or ResolvedInterfaceStorage.from_metadata(value)
            )
        selected_storage.validate_view(interface.window_view)
        if dataset_metadata is not None and value is not dataset_metadata:
            # Fitting or an explicit declaration must agree with the encoded supervised data.
            features = _part_features(dataset_metadata, spec)
            _assert_compatible(interface.signature(), features.signature(), name)
        storage[name] = selected_storage.model_copy(
            update=portable_settings(
                selected_storage.model_dump(
                    include={"split_paths", "static_features_path"}
                ),
                project,
            )
        )
        if interface.image_sources:
            interface = interface.model_copy(
                update={
                    "image_sources": {
                        view: source.model_copy(
                            update=portable_settings(
                                source.model_dump(
                                    include={
                                        "path",
                                        "time_index_path",
                                        "video_index_paths",
                                    }
                                ),
                                project,
                            )
                        )
                        for view, source in interface.image_sources.items()
                    }
                }
            )
        interfaces[name] = interface

    for name, binding in config.policy_bindings.items():
        if name not in interfaces:
            raise ValueError(f"policy_bindings: unknown interface {name!r}")
        interfaces[name] = interfaces[name].model_copy(update={"policy": binding})

    if config.model.backbone is None:
        raise ValueError("model backbone has not been resolved")
    execution = ModelExecution(
        config.model.backbone,
        interfaces,
        training,
        embedding_layer_names=config.run.export.embedding_layer_names,
        interface_storage=storage,
    )
    if history_only:
        validate_history_transfer(source, execution, history_interface)
    curriculum = supervised[0].curriculum if supervised else None
    resolved = ResolvedSequifierConfig(
        run=config.run,
        execution=execution,
        backbone_repository_path=(
            str(rollout_root / "backbones" / repository.backbone_id)
            if (repository := execution.backbone.repository)
            else None
        ),
        model_metadata_paths=metadata_paths,
        dataset_training=datasets,
        training_plan=resolved_phases,
        initialize_from=config.initialize_from,
        actor_initialization=config.actor_initialization,
        policy_data=policy_data if has_policy else None,
        curriculum_training=curriculum is not None,
        curriculum_column=curriculum.column if curriculum else None,
        run_mode=training_run_mode(resolved_phases),
    )
    if authored.run.reproducibility.seed == "random":
        resolved._random_seed_inputs = (authored, metadata_by_part)
    if has_policy:
        resolved._prepared_inputs = prepared_inputs
    from sequifier.config.input_contract_resolution import validate_input_contracts
    from sequifier.io.output_paths import resolve_training_output_paths

    validate_input_contracts(config, resolved)
    resolve_training_output_paths(resolved.run)
    return resolved


def prepare_locked_run(config, seed=None):
    """Resolve random-seeded inputs against the checkpoint selected under the run lock."""
    policy = config.run.effective_resume_policy()
    if config.run.recovery.resume.policy != policy:
        config = config.model_copy(update={"run": config.run.model_copy(deep=True)})
        config.run.recovery.resume.policy = policy
    if config._random_seed_inputs is None:
        return config
    if seed is None:
        from sequifier.artifacts.run_checkpoint import read_resume_seed

        seed = read_resume_seed(config.run, identity=config._command_identity)
    if seed is None or seed == config.seed:
        return config
    authored, metadata = config._random_seed_inputs
    authored = authored.model_copy(deep=True)
    authored.run.reproducibility.seed = seed
    authored.run.retrain = config.run.retrain
    resolved = resolve_training_run(authored, metadata_by_part=metadata)
    resolved._random_seed_inputs = config._random_seed_inputs
    resolved._command_identity = config._command_identity
    return resolved


def policy_run_config(
    config: ResolvedSequifierConfig,
    phases,
    *,
    index=0,
    resume=None,
):
    """Select resolved inputs for one native policy lifecycle."""
    from sequifier.artifacts.run_checkpoint import checkpoint_path
    from sequifier.config.components import ResumeConfig
    from sequifier.rl.run_config import ResolvedPolicyRun

    if config.execution.options.layer_type_dtypes and not all(
        phase.algorithm == "policy_imitation" for phase in config.training_plan
    ):
        # Keep supervised precision overrides out of mixed-plan policy groups.
        options = config.execution.options.model_copy(
            update={"layer_type_dtypes": None}
        )
        settings = config.run.execution
        precision = settings.precision.model_copy(update={"layer_type_dtypes": None})
        run = config.run.model_copy(
            update={"execution": settings.model_copy(update={"precision": precision})}
        )
        config = config.model_copy(
            update={"execution": replace(config.execution, options=options), "run": run}
        )
    names = {phase.model_interface for phase in phases}
    if len(names) != 1:
        raise ValueError("a native policy lifecycle requires one interface")
    name = next(iter(names))
    actor_initialization = config.actor_initialization if index == 0 else "attach"
    resume = resume or config.run.recovery.resume or ResumeConfig()
    path = str(checkpoint_path(config, resume=resume))
    resume = resume.model_copy(
        update={
            "checkpoint_path": str(
                checkpoint_path(config, resume=resume, for_read=True)
            )
        }
    )
    return ResolvedPolicyRun(
        parent=config,
        phase_offset=index,
        policy=config.policy_binding(name),
        phases=tuple(phases),
        initialize_from=config.initialize_from if index == 0 else None,
        actor_initialization=actor_initialization,
        resume=resume,
        checkpoint_path=path,
    )
