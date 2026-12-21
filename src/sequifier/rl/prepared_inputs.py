"""Run-owned source identities, episode catalogs and policy partitions."""

import json
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from sequifier.artifacts.dependencies import DependencyManifest
from sequifier.config.policy_config import PolicyBinding
from sequifier.config.policy_inputs import PolicyFittingSpec
from sequifier.diagnostics import InputError, brief
from sequifier.io.episode_cache import EpisodeCache
from sequifier.io.memory_budget import resident_bytes
from sequifier.runtime.resource_accounting import ResourceAccounting
from sequifier.trajectory.sources import ResolvedSequenceSource, resolve_source


@dataclass(frozen=True)
class RunInputs:
    sources: dict[str, ResolvedSequenceSource]
    dependencies: DependencyManifest


def _data_policy_contract(policy):
    """Episode interpretation and eligibility, independent of fitted feature codecs."""
    binding = policy.binding if isinstance(policy, PolicyFittingSpec) else policy
    return {
        "binding": binding.model_dump(
            mode="json", include=set(PolicyBinding.model_fields)
        ),
        "context_length": policy.context_length,
        "interface_name": policy.interface_name,
        "observation_columns": policy.observation_columns,
        "static_columns": policy.static_columns,
        "raw_mask_column": policy.raw_mask_column,
        "action_columns": policy.action_columns,
        "input_encoding": policy.input_encoding,
    }


class PreparedTrainingInputs:
    """Private, in-memory preparation shared from metadata fitting through execution.

    Source interpretation keys episode records and split membership. Each
    execution codec owns its views and caches for the run. Fitting views are
    released as soon as metadata has been fitted.
    """

    def __init__(self, root="."):
        self._sources = {}
        self._baseline = DependencyManifest(root)
        self._inputs = {}
        self._episode_records = {}
        self._memberships = {}
        self._partitions = {}
        self._imitation_views = {}
        self._catalogs = {}
        self._preference_manifests = {}
        self._episode_caches = []
        self.accounting = ResourceAccounting()
        self._prepared_storage = self.accounting.allocation("prepared_data")
        self._running = False

    def episode_cache(self, capacity):
        cache = EpisodeCache(capacity, self.accounting.allocation("episode_caches"))
        self._episode_caches.append(cache)
        return cache

    def measure(self):
        roots = (
            self._inputs,
            self._sources,
            self._baseline,
            self._episode_records,
            self._memberships,
            self._partitions,
            self._imitation_views,
            self._catalogs,
            self._preference_manifests,
        )
        seen = {id(self), *(id(cache) for cache in self._episode_caches)}
        self._prepared_storage.resize(resident_bytes(roots, seen))

    def _clear_data(self):
        for cache in self._episode_caches:
            cache.clear()
        self._episode_caches.clear()
        self._episode_records.clear()
        self._memberships.clear()
        self._partitions.clear()
        self._imitation_views.clear()
        self._catalogs.clear()
        self._preference_manifests.clear()

    def release_data(self):
        self._clear_data()
        self.measure()

    def close(self):
        self._clear_data()
        self._inputs.clear()
        self._sources.clear()
        # Retain source file versions across runs using the resolved config.
        self._prepared_storage.resize(0)

    @contextmanager
    def run_scope(self):
        if self._running:
            yield
            return
        self._running = True
        try:
            with self.accounting.activate():
                yield
        finally:
            self.close()
            self._running = False
            self.accounting = ResourceAccounting()
            self._prepared_storage = self.accounting.allocation("prepared_data")

    @classmethod
    def for_run(cls, config):
        if config._prepared_inputs is None:
            config._prepared_inputs = cls(config.project_root)
        return config._prepared_inputs

    def preference_pairs(self, path):
        from sequifier.trajectory.preferences import PreferenceManifest

        if path not in self._preference_manifests:
            records = self._baseline.read_json(Path(path))
            self._preference_manifests[path] = PreferenceManifest.model_validate(
                records
            ).pairs
        return self._preference_manifests[path]

    def phase_dependencies(self, config, phase, inputs):
        refs = phase.data_sources
        names = set()
        for ref in refs:
            if partition := config.partitions.get(ref.source):
                names.update(partition.sources)
            else:
                names.add(ref.source)
        if refs.kind == "preference":
            preferences = {name: config.preferences[name] for name in names}
            names = set()
            for path in preferences.values():
                for pair in self.preference_pairs(path):
                    names.update((pair.chosen.source, pair.rejected.source))
            if names - inputs.sources.keys():
                raise InputError(
                    f"preferences reference unknown sources: {brief(sorted(names - inputs.sources.keys()))}"
                )
        else:
            preferences = {}
        sources = {name: inputs.sources[name] for name in sorted(names)}
        dependencies = DependencyManifest(config.project_root)
        for source in sources.values():
            dependencies.merge(source.dependencies)
        dependencies.include_files(inputs.dependencies, preferences.values())
        return sources, preferences, dependencies

    def source(self, declaration, root):
        key = json.dumps((str(root), declaration.model_dump(mode="json")))
        if key not in self._sources:
            self._sources[key] = resolve_source(declaration, root)
        return self._sources[key]

    def resolve(self, config):
        sources = {
            name: self.source(source, config.project_root)
            for name, source in config.sources.items()
        }
        key = json.dumps(
            {
                "sources": {name: id(source) for name, source in sources.items()},
                "preferences": config.preferences,
            }
        )
        if key not in self._inputs:
            dependencies = DependencyManifest(config.project_root)
            for source in sources.values():
                dependencies.merge(source.dependencies)
            for path in config.preferences.values():
                dependencies.add(path)
            self._baseline.merge(dependencies)
            self._inputs[key] = RunInputs(sources, dependencies)
        return self._inputs[key]

    @contextmanager
    def fitting_phase(self, config, phase, policy, inputs):
        start = len(self._episode_caches)
        try:
            yield self._prepare_phase(config, phase, policy, inputs, fitting=True)
        finally:
            for cache in self._episode_caches[start:]:
                cache.clear()
            del self._episode_caches[start:]
            self.measure()

    def _prepare_phase(self, config, phase, policy, inputs, *, fitting=False):
        from sequifier.io.policy_dataset import PolicyDataCatalog
        from sequifier.rl.registry import BUILTIN_ALGORITHMS

        algorithm = BUILTIN_ALGORITHMS[phase.algorithm]
        prepare = (
            algorithm.prepare_for_fitting if fitting else None
        ) or algorithm.prepare_data
        if prepare is None:
            return None
        sources, preferences, dependencies = self.phase_dependencies(
            config, phase, inputs
        )
        catalog_key = json.dumps(
            {
                "sources": {name: id(source) for name, source in sources.items()},
                "policy": _data_policy_contract(policy),
                "episode_cache_size": config.episode_cache_size,
            }
        )
        partition_key = json.dumps(
            {
                "catalog": catalog_key,
                "preferences": preferences,
                "partitions": {
                    name: view.model_dump() for name, view in config.partitions.items()
                },
                "seed": config.seed,
            }
        )
        if fitting:
            catalog_views, partitions = {}, {}
            view_key = catalog_key
        else:
            codec_key = json.dumps(policy.model_dump(mode="json"))
            catalog_views = self._catalogs
            view_key = (catalog_key, codec_key)
            partitions = self._partitions.setdefault((partition_key, codec_key), {})
        if view_key not in catalog_views:
            catalog_views[view_key] = PolicyDataCatalog(
                sources,
                policy,
                config.episode_cache_size,
                preference_manifests=self._preference_manifests,
                episode_records=self._episode_records.setdefault(catalog_key, {}),
                cache_owner=self,
            )
        return prepare(
            config,
            phase,
            catalog_views[view_key],
            partitions,
            self._memberships.setdefault(partition_key, {}),
        )

    def prepare(
        self, config, phases, policy, inputs, execution, *, prior_training=None
    ):
        from sequifier.io.preference_dataset import check_preference_holdout
        from sequifier.rl.offline_data import OfflineData

        if prior_training is None and any(
            p.algorithm == "dpo" and p.evaluation for p in phases[1:]
        ):
            prior_training = set()
        data = []
        for phase in phases:
            try:
                part = self._prepare_phase(config, phase, policy, inputs)
                if part is not None and prior_training is not None:
                    check_preference_holdout(part, prior_training)
                if phase.algorithm == "policy_imitation":
                    if not isinstance(part, OfflineData):
                        raise ValueError(
                            "imitation learning requires an offline decision dataset"
                        )
                    support = execution.interface(
                        policy.interface_name
                    ).decoder.support_length
                    attention = execution.options.attention
                    key = (id(part), attention, support)
                    if key not in self._imitation_views:
                        self._imitation_views[key] = part.for_imitation(
                            policy, attention, support
                        )
                    part = self._imitation_views[key]
                data.append(part)
            except (ValueError, KeyError, FileNotFoundError) as error:
                raise ValueError(f"phases.{phase.name}: {error}") from error
        self.measure()
        return data
