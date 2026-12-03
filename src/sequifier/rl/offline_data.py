"""Offline phase partitioning and frozen-codec validation."""

from dataclasses import dataclass, field

from sequifier.io.iql_dataset import IQLTransitionDataset
from sequifier.io.policy_dataset import EpisodeDecisions, episode_partition_indices
from sequifier.rl.offline_windows import ImitationWindows


@dataclass
class OfflineData:
    training: EpisodeDecisions
    validation: EpisodeDecisions
    validation_sizes: tuple[int, ...] = ()
    windows: ImitationWindows | None = field(default=None, init=False)
    decision_reason: str | None = field(default=None, init=False)
    transitions: tuple[IQLTransitionDataset, IQLTransitionDataset] | None = field(
        default=None, init=False
    )

    def prepare_transitions(self):
        if self.transitions is None:
            self.transitions = (
                IQLTransitionDataset(self.training),
                IQLTransitionDataset(self.validation),
            )
        return self.transitions

    @property
    def contract(self):
        contract: list[dict] = [
            {
                "episodes": len(part.episode_ids),
                "decisions": len(part),
            }
            for part in (self.training, self.validation)
        ]
        contract[1]["selection"] = self.validation.cache_key
        if self.windows is not None:
            contract[0]["training_view"] = self.windows.contract
        elif self.decision_reason is not None:
            contract[0]["training_view"] = {
                "mode": "decision",
                "reason": self.decision_reason,
            }
        return contract

    def for_imitation(self, policy, attention, support):
        data = OfflineData(self.training, self.validation, self.validation_sizes)
        if policy.decision_position != -1:
            data.decision_reason = "policy.decision_position is not the final position"
        elif attention != "causal":
            data.decision_reason = "model execution does not use causal attention"
        else:
            data.windows = ImitationWindows(self.training, policy, support)
        return data

    def fitting_dataset(self):
        return self.training

    def validate(self, interface):
        for part in (self.training, self.validation):
            part.validate_features()
            part.validate_normalization(interface)
        if self.transitions is not None:
            for transitions in self.transitions:
                transitions.validate_normalization(interface)


def prepare_offline(run, phase, catalog, cache, membership):
    # The cache belongs to one run: budgets and optimizers do not affect partitions.
    key = (
        "offline",
        tuple(ref.source for ref in phase.sources),
        tuple(ref.source for ref in (phase.evaluation.sources or [])),
    )
    if key in cache:
        return cache[key]

    validation_sizes = []

    def select(refs, *, held_out=False):
        from sequifier.io.episode_corpus import EpisodeView

        views = []
        for ref in refs:
            partition = run.partitions.get(ref.source)
            if partition is None:
                part = catalog.dataset([ref.source])
            else:
                population = catalog.dataset(partition.sources)
                validate_reward_coverage(population)
                identity = (
                    "episodes",
                    tuple(partition.sources),
                    partition.validation_fraction,
                    run.seed,
                )
                if identity not in membership:
                    indices = episode_partition_indices(
                        population,
                        partition.validation_fraction,
                        run.seed,
                    )
                    membership[identity] = tuple(
                        {population.sequence_ids[i] for i in subset}
                        for subset in indices
                    )
                allowed = membership[identity][int(partition.split == "validation")]
                part = catalog.dataset([partition.part])
                part = part.subset(
                    i
                    for i, sequence in enumerate(part.sequence_ids)
                    if sequence in allowed
                )
                if held_out and len(part.episodes):
                    view = part.episodes.indexed_view(0)
                    if view is not None and view.is_fitting_split:
                        raise ValueError(
                            f"{phase.name}: the frozen metadata was fitted on held-out {ref.source}"
                        )
            validate_reward_coverage(part)
            views.append(part.episodes)
            if held_out:
                validation_sizes.append(len(part))
        return EpisodeDecisions(
            EpisodeView.combine(views),
            catalog.config,
            episode_cache_size=catalog.cache_size,
            cache_owner=catalog.cache_owner,
        )

    training = select(phase.sources)
    validation = select(phase.evaluation.sources, held_out=True)
    for part in (training, validation):
        validate_reward_coverage(part)
    if not len(training) or not len(validation):
        raise ValueError(
            f"phases.{phase.name}: nonempty train and validation partitions required"
        )
    data = OfflineData(training, validation, tuple(validation_sizes))
    cache[key] = data
    return data


def validate_reward_coverage(part):
    if missing := [
        episode
        for episode, reason in part.exclusions.items()
        if reason == "missing_rewards"
    ]:
        raise ValueError(
            f"return conditioning requires recorded rewards for episodes {missing[:10]}"
        )


def prepare_iql(run, phase, catalog, cache, membership):
    decisions = prepare_offline(run, phase, catalog, cache, membership)
    key = ("iql", id(decisions))
    if key not in cache:
        data = OfflineData(
            decisions.training, decisions.validation, decisions.validation_sizes
        )
        data.prepare_transitions()
        cache[key] = data
    return cache[key]
