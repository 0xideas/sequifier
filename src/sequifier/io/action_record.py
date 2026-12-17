"""Flat record fields shared by policy decisions, trajectory logs and tables."""

from dataclasses import dataclass
from functools import lru_cache

import polars as pl

from sequifier.config.column_names import INCOMING_ACTION_PRESENT, TRANSITION_COLUMNS
from sequifier.diagnostics import InputError, brief, field_diff


@dataclass(frozen=True)
class ActionRecordField:
    action: str
    key: str
    kind: str

    @property
    def missing(self):
        if self.kind == "latent":
            return float("nan")
        if self.kind == "component":
            return -2
        return None


class ActionRecordLayout:
    def __init__(self, actions):
        used = {name for name, kind in actions}
        real = [name for name, kind in actions if kind == "real"]

        def auxiliary_keys(prefix):
            keys = {}
            # Reserve the longest names first when an action resembles a metadata key.
            for name in sorted(real, key=len, reverse=True):
                key = prefix + name
                while key in used:
                    key = prefix + key
                keys[name] = key
                used.add(key)
            return keys

        self.latents = auxiliary_keys("__policy_latent:")
        self.components = auxiliary_keys("__policy_component:")
        self.fields = (
            *(ActionRecordField(name, name, kind) for name, kind in actions),
            *(ActionRecordField(name, self.latents[name], "latent") for name in real),
            *(
                ActionRecordField(name, self.components[name], "component")
                for name in real
            ),
        )
        self.keys = frozenset(used)

    def pack(self, values, latents, components):
        return {
            **values,
            **{self.latents[name]: value for name, value in latents.items()},
            **{self.components[name]: value for name, value in components.items()},
        }

    def unpack_auxiliary(self, record):
        return (
            {name: record[key] for name, key in self.latents.items() if key in record},
            {
                name: record[key]
                for name, key in self.components.items()
                if key in record
            },
        )


@lru_cache(maxsize=128)
def _layout(actions):
    return ActionRecordLayout(actions)


def action_record_layout(config):
    return _layout(tuple((name, field.type) for name, field in config.actions.items()))


class RecordedActions:
    """Bind policy actions to stored columns and carry their replay fields with them."""

    @staticmethod
    def fitted_columns(metadata, aliases=None):
        """Older masked datasets recorded actions only as mask exemptions."""
        names = metadata.arrival_action_columns or metadata.mask_exempt_columns
        return {name: name for name in names if name != INCOMING_ACTION_PRESENT} | (
            aliases or {}
        )

    @staticmethod
    def presence(data, columns):
        """Resolve the joint action before any nulls are replaced with model values."""
        flag = INCOMING_ACTION_PRESENT
        fields = pl.col(list(columns))
        if flag in data.columns:
            values = data[flag]
            if values.null_count() or not (
                values.dtype == pl.Boolean
                or (values.dtype.is_numeric() and values.is_in([0, 1]).all())
            ):
                raise InputError(f"{flag}: expected a boolean or 0/1 presence flag")
            present = values.cast(pl.Boolean)
        else:
            present = data.select(
                pl.any_horizontal(fields.is_not_null()).alias(flag)
            ).to_series()
        if columns:
            incomplete = pl.any_horizontal(fields.is_null()) & present
            if data.select(incomplete.any()).item():
                raise InputError("Every arrival requires a complete incoming action")
        return present

    @staticmethod
    def resolve_columns(names, aliases, recorded=None, *, mask_column=None):
        """Resolve physical columns before the table reader interprets their labels."""
        if unknown := aliases.keys() - names:
            raise InputError(f"Unknown policy actions: {brief(sorted(unknown))}")
        defaults = recorded or {name: name for name in names}
        columns = {name: defaults[name] for name in names if name in defaults} | aliases
        if columns.keys() != names:
            raise InputError(
                f"Recorded action columns differ from policy actions: {field_diff(names, columns)}"
            )
        physical = set(columns.values())
        if len(physical) != len(columns):
            raise InputError("Multiple actions use the same recorded column")
        if recorded and physical != set(recorded.values()):
            raise InputError(
                "Action mappings must use the recorded action columns: "
                f"{field_diff(recorded.values(), physical)}"
            )
        if physical.intersection((*TRANSITION_COLUMNS, INCOMING_ACTION_PRESENT)):
            raise InputError("Action columns must be distinct from transition fields")
        if mask_column in physical:
            raise InputError(
                "Action columns must be distinct from the observation mask"
            )
        return columns

    def __init__(self, policy, aliases, recorded=None, *, mask_column=None):
        names = policy.actions.keys()
        columns = self.resolve_columns(
            names, aliases, recorded, mask_column=mask_column
        )
        inputs = {*policy.observation_columns, *policy.static_columns}
        if inputs.intersection(aliases.values()):
            raise InputError("Action and observation columns must be distinct")
        self.columns = columns
        self.recorded = recorded

        # A plain table declares its aliases at read time. For a permutation of
        # named action columns, the stored record follows the original names.
        self.renames = {}
        defaults = recorded or {name: name for name in names}
        if columns == defaults or (not recorded and set(columns.values()) != names):
            return
        original = {column: name for name, column in defaults.items()}
        source = _layout(
            tuple(
                (original[columns[name]], field.type)
                for name, field in policy.actions.items()
            )
        )
        target = action_record_layout(policy)
        self.renames = {
            old.key: new.key
            for old, new in zip(source.fields, target.fields, strict=True)
            if old.key != new.key
        }

    def remap(self, record):
        if not self.renames or not record:
            return record
        return {self.renames.get(key, key): value for key, value in record.items()}

    def context(self, frames):
        if not self.renames:
            return frames
        return tuple(
            step.model_copy(
                update={"previous_action": self.remap(step.previous_action)}
            )
            for step in frames
        )
