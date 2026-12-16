"""Offline phase partitioning and frozen-codec validation."""

from dataclasses import dataclass, field

from sequifier.diagnostics import InputError, brief
from sequifier.io.iql_dataset import IQLTransitionDataset
from sequifier.io.policy_dataset import EpisodeDecisions, episode_partition_indices
from sequifier.rl.offline_windows import ImitationWindows


@dataclass
class OfflineData:
    training: EpisodeDecisions
    validation: EpisodeDecisions | None
    validation_sizes: tuple[int, ...] = ()
    windows: ImitationWindows | None = field(default=None, init=False)
    decision_reason: str | None = field(default=None, init=False)
    transitions: tuple[IQLTransitionDataset, IQLTransitionDataset | None] | None = (
        field(default=None, init=False)
    )

    def prepare_transitions(self):
        if self.transitions is None:
            self.transitions = (
                IQLTransitionDataset(self.training),
                IQLTransitionDataset(self.validation)
                if self.validation is not None
                else None,
            )
        return self.transitions

    @property
    def contract(self):
        training: dict = {
            "episodes": len(self.training.episode_ids),
            "decisions": len(self.training),
        }
        if self.windows is not None:
            training["training_view"] = self.windows.contract
        elif self.decision_reason is not None:
            training["training_view"] = {
                "mode": "decision",
                "reason": self.decision_reason,
            }
        validation = self.validation
        return [
            training,
            {
                "episodes": len(validation.episode_ids),
                "decisions": len(validation),
                "selection": validation.selection,
            }
            if validation is not None
            else None,
        ]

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
            if part is not None:
                part.validate_features()
                part.validate_normalization(interface)
        if self.transitions is not None:
            for transitions in self.transitions:
                if transitions is not None:
                    transitions.validate_normalization(interface)


def _validate_holdout(phase, catalog, training, validation):
    """Compare only selected episodes, using the same identities as DPO."""
    sequences = {seq for _, part in training for seq in part.sequence_ids}
    groups = {
        group for _, part in training for group in part.group_ids if group is not None
    }
    for name, part in validation:
        if not len(part):
            continue
        view = catalog.sources[name].view
        if view is not None and (
            view.is_fitting_split
            or not view.fitted_sequences.isdisjoint(part.sequence_ids)
        ):
            raise ValueError(
                f"{phase.name}: the frozen metadata was fitted on held-out {name}"
            )
        if not sequences.isdisjoint(part.sequence_ids):
            raise ValueError(
                f"{phase.name}: held-out {name} shares an episode with training"
            )
        if not groups.isdisjoint(part.group_ids):
            raise ValueError(
                f"{phase.name}: held-out {name} shares a group with training"
            )

    # The partitioner already groups duplicate rows within one physical source.
    if len({name for name, _ in training + validation}) == 1:
        return

    def signatures(parts):
        for _, part in parts:
            # A table scan can also return rows outside the selected partition.
            content = part.content_signatures()
            for sequence in part.sequence_ids:
                if sequence in content:
                    yield content[sequence]

    if not set(signatures(training)).isdisjoint(signatures(validation)):
        raise ValueError(
            f"{phase.name}: held-out episodes share recorded content with training"
        )


def prepare_offline(run, phase, catalog, cache, membership):
    # The cache belongs to one run: budgets and optimizers do not affect partitions.
    evaluation = phase.data_sources.evaluation
    key = (
        "offline",
        tuple(ref.source for ref in phase.sources),
        tuple(ref.source for ref in evaluation),
    )
    if key in cache:
        return cache[key]

    def select(refs):
        parts = []
        for ref in refs:
            partition = run.partitions.get(ref.source)
            name = partition.part if partition is not None else ref.source
            part = catalog.dataset([name])
            if partition is not None:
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
                part = part.subset(
                    i
                    for i, sequence in enumerate(part.sequence_ids)
                    if sequence in allowed
                )
            validate_reward_coverage(part)
            parts.append((name, part))
        return parts

    def combine(parts):
        from sequifier.io.episode_corpus import EpisodeView

        return EpisodeDecisions(
            EpisodeView.combine([part.episodes for _, part in parts]),
            catalog.config,
            episode_cache_size=catalog.cache_size,
            cache_owner=catalog.cache_owner,
        )

    selected = select(phase.sources)
    held_out = select(evaluation)
    if held_out:
        _validate_holdout(phase, catalog, selected, held_out)
    training = combine(selected)
    validation = combine(held_out) if held_out else None
    if not len(training):
        raise ValueError(f"phases.{phase.name}: training partition must be nonempty")
    if validation is not None and not len(validation):
        raise ValueError(f"phases.{phase.name}: evaluation partition must be nonempty")
    data = OfflineData(training, validation, tuple(len(part) for _, part in held_out))
    cache[key] = data
    return data


def validate_reward_coverage(part):
    if missing := [
        episode
        for episode, reason in part.exclusions.items()
        if reason == "missing_rewards"
    ]:
        raise InputError(
            f"return conditioning requires recorded rewards for episodes {brief(missing)}"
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
