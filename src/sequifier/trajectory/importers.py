"""Episode readers for resolved tables, indexed splits, and committed sequences."""

from sequifier.config.policy_inputs import PolicyEpisodeSpec
from sequifier.config.policy_train_config import SequenceSourceConfig
from sequifier.io.sequence import ContextObservation
from sequifier.trajectory.sources import ResolvedSequenceSource, resolve_source
from sequifier.trajectory.tables import table_episodes


def trajectory_seed_context(seed, execution):
    seed_actions = seed.valid_actions
    seed_returns = execution.get("seed_returns") or [None] * len(seed_actions)
    columns = seed.observation_columns
    context = tuple(
        ContextObservation(
            observation={
                name: seed.observations[name][i - len(seed_actions)] for name in columns
            },
            masked=seed.observation_mask[i - len(seed_actions)],
            previous_action=action,
            desired_return=seed_returns[i],
        )
        for i, action in enumerate(seed_actions[:-1])
    )
    return context, seed_actions[-1]


def source_episodes(
    source: SequenceSourceConfig | ResolvedSequenceSource,
    policy: PolicyEpisodeSpec,
    *,
    directory=None,
    consistent=(),
    auxiliary=(),
    stored_policy=None,
    depth=None,
):
    resolved: ResolvedSequenceSource = (
        resolve_source(source) if isinstance(source, SequenceSourceConfig) else source
    )
    policy.validate_source_units(resolved.declaration.units)
    return table_episodes(
        resolved,
        policy,
        directory=directory,
        consistent=consistent,
        auxiliary=auxiliary,
        stored_policy=stored_policy,
        depth=depth,
    )
