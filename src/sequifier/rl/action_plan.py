"""Compile the policy binding against the model's decoder branches."""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from typing import cast

import torch
from torch import Tensor

from sequifier.config.policy_config import ActionFieldConfig
from sequifier.diagnostics import InputError, brief
from sequifier.helpers import PANDAS_TO_TORCH_TYPES
from sequifier.io.action_record import action_record_layout
from sequifier.io.actions import decode_action_value, inactive_action
from sequifier.io.policy_materialization import feedback_ids
from sequifier.io.preprocessing import normalize_input_values, normalize_values
from sequifier.io.values import DomainValue
from sequifier.model.decoders import AutoregressiveTransformerDecoderBranch


@dataclass
class ActionDecision:
    """Batched executable values and the real-valued data needed to replay them."""

    values: dict[str, Tensor] = field(default_factory=dict)
    latents: dict[str, Tensor] = field(default_factory=dict)
    components: dict[str, Tensor] = field(default_factory=dict)

    def cpu(self) -> "ActionDecision":
        return ActionDecision(
            {name: value.cpu() for name, value in self.values.items()},
            {name: value.cpu() for name, value in self.latents.items()},
            {name: value.cpu() for name, value in self.components.items()},
        )


@dataclass(frozen=True)
class ActionField:
    spec: ActionFieldConfig
    inactive: DomainValue
    activity: dict[str, tuple[DomainValue, ...]]
    support: tuple[int, ...]


class ActionExecutionPlan:
    def __init__(self, actor, decoder, *, horizontal=None):
        interface = actor.interface
        actions = actor.config.actions
        dependencies = {name: set(field.active_when) for name, field in actions.items()}
        self.feedback = []
        self.feedback_ids = {}
        groups = [tuple(actor.config.action_order)]
        if horizontal is not None:
            groups = self._action_groups(actor, horizontal)
        self.independent = {}
        self.prefix_steps = {}
        self.has_autoregression = len(groups) > 1
        for branch_name, branch in decoder.branches.items():
            targets = tuple(name for name in branch.target_columns if name in actions)
            if not targets:
                continue
            if isinstance(branch, AutoregressiveTransformerDecoderBranch):
                if tuple(branch.target_columns[: len(targets)]) != targets:
                    raise ValueError(
                        "autoregressive actions must include all preceding decoder targets"
                    )
                self.has_autoregression |= len(targets) > 1
                previous = None
                for name in targets:
                    self.prefix_steps[name] = (branch_name, previous)
                    if previous is not None:
                        dependencies[name].add(previous)
                    previous = name
            else:
                self.independent[branch_name] = tuple(
                    tuple(name for name in targets if name in group) for group in groups
                )

        self.dependencies = dependencies
        resolved = set()
        self.groups = []
        for index, group in enumerate(groups):
            # Each horizontal group consumes the previous group's feedback.
            if index:
                for name in group:
                    dependencies[name].update(self.feedback[index - 1].values())
            pending = [name for name in actor.config.action_order if name in group]
            order = []
            while pending:
                ready = next(
                    (name for name in pending if dependencies[name] <= resolved), None
                )
                if ready is None:
                    raise ValueError(
                        "action activity/decoder dependencies are cyclic or unknown"
                    )
                order.append(ready)
                resolved.add(ready)
                pending.remove(ready)
            self.groups.append(tuple(order))

        self.entropy_is_exact = not self.has_autoregression and all(
            not field.active_when
            and field.lower is None
            and field.upper is None
            and not field.atoms
            for field in actions.values()
        )
        self.order = tuple(name for group in self.groups for name in group)
        self.position = actor.config.decision_position
        self.fields = {}
        self.record_layout = action_record_layout(actor.config)
        for name in self.order:
            spec = actions[name]
            support = ()
            if spec.type == "categorical":
                decoder_indices = {
                    global_id: index
                    for index, global_id in enumerate(
                        interface.target_decoder_ids[name]
                    )
                }
                support = tuple(
                    decoder_indices[i] for i in actor.action_decoder_ids(name)
                )
                if spec.active_when and spec.inactive_value not in spec.values:
                    raise ValueError(
                        f"{name}: inactive categorical value must be executable"
                    )

            activity = {}
            for predecessor, labels in spec.active_when.items():
                parent = actions[predecessor]
                if parent.type == "categorical":
                    if any(label not in parent.values for label in labels):
                        raise ValueError(
                            f"{name}: activity condition uses an unknown category"
                        )
                    labels = [parent.values.index(label) for label in labels]
                activity[predecessor] = tuple(labels)
            self.fields[name] = ActionField(
                spec,
                inactive_action(spec),
                activity,
                support,
            )
        self.action_names = tuple(actions)
        # A direct continuous-action decoder commonly repeats one coordinate
        # distribution across the entire action horizon.
        first = actions[self.order[0]]
        self.shared_real_field = (
            first
            if len(self.order) > 1
            and not self.has_autoregression
            and not self.prefix_steps
            and first.type == "real"
            and not first.active_when
            and all(actions[name] == first for name in self.order)
            else None
        )
        # A recorded prefix must be validated before the next field consumes it.
        # Independent categoricals can instead share a likelihood calculation,
        # even when their decoder vocabularies differ.
        categories = {}
        if not self.has_autoregression:
            for name, field in self.fields.items():
                if field.support and not field.activity:
                    categories.setdefault(len(field.support), []).append(name)
        self.categorical_groups = tuple(
            tuple(names) for names in categories.values() if len(names) > 1
        )
        self._indices = {}

    def _action_groups(self, actor, horizontal):
        """Only completed actions are known before the environment returns a row."""
        actions = actor.config.actions
        indices = {
            name: index
            for index, targets in enumerate(horizontal.target_groups)
            for name in targets
            if name in actions
        }
        if missing := actions.keys() - indices.keys():
            raise InputError(
                f"Horizontal policy actions need temporal groups: {brief(sorted(missing))}"
            )
        for name, index in indices.items():
            for other in actions[name].active_when:
                if indices.get(other, index) > index:
                    raise ValueError(
                        f"{name}: activity depends on {other!r} in a later horizontal group"
                    )
        last = max(indices.values())
        bound = actor.config.previous_action_inputs
        for index, columns in enumerate(horizontal.groups[:last]):
            if horizontal.views[index]:
                raise ValueError(
                    "Horizontal policy image observations must follow all action feedback"
                )
            feedback = {}
            for column in columns:
                name = bound.get(column)
                if name is None or indices[name] != index:
                    raise ValueError(
                        f"Horizontal policy group {index} needs action feedback for "
                        f"{column!r} before later actions can be selected"
                    )
                if actor.interface.generation_inputs.get(column) == "observed_history":
                    raise ValueError(
                        f"Horizontal policy group {index} needs {column!r} for action "
                        "feedback. Remove its observed_history setting."
                    )
                action = actions[name]
                if action.type == "categorical":
                    self.feedback_ids[column] = feedback_ids(
                        actor.interface,
                        column,
                        action.values,
                        storage=actor.config.raw_inputs,
                    )
                feedback[column] = name
            self.feedback.append(feedback)
        return [
            tuple(name for name in targets if name in actions)
            for targets in horizontal.target_groups[: last + 1]
        ]

    def group_inputs(self, index, decision: ActionDecision, interface, statistics):
        """Encode executed values exactly as the next policy history will."""
        result = {}
        for column, action in self.feedback[index].items():
            value = decision.values[action]
            dtype = interface.column_data_types[column]
            if column in self.feedback_ids:
                ids = torch.tensor(self.feedback_ids[column], device=value.device)
                value = ids[value.long()]
            elif column in statistics:
                value = cast(
                    Tensor, normalize_input_values(value, statistics[column], dtype)
                )
            result[column] = value.to(PANDAS_TO_TORCH_TYPES[dtype])
        return result

    def from_record(self, actions: Mapping[str, Tensor]) -> ActionDecision:
        """Translate a table or trajectory batch into the internal decision."""
        if actions.keys() - self.record_layout.keys:
            raise ValueError("joint action contains unknown fields")
        return ActionDecision(
            {name: actions[name] for name in self.action_names if name in actions},
            *self.record_layout.unpack_auxiliary(actions),
        )

    def to_record(self, decision: ActionDecision) -> dict[str, Tensor]:
        """Pack a decision in the existing flat action record format."""
        return self.record_layout.pack(
            decision.values, decision.latents, decision.components
        )

    def domain_action(
        self, decision: ActionDecision, index: int = 0
    ) -> dict[str, DomainValue]:
        return {
            name: decode_action_value(
                decision.values[name][index].item(), self.fields[name].spec
            )
            for name in self.action_names
        }

    def outputs(
        self,
        decoder,
        context,
        statistics,
        decision: ActionDecision,
        support,
        *,
        group=0,
    ) -> Iterator[tuple[str, Tensor]]:
        """Yield each decoder output using the values chosen at earlier steps."""
        outputs = {}
        names = self.groups[group]
        for branch_name, targets in self.independent.items():
            if targets[group]:
                branch = decoder.branches[branch_name]
                outputs.update(branch.decode_targets(context, targets[group]))
        prefixes = {}
        for name in names:
            if name not in self.prefix_steps:
                yield name, outputs[name]
                continue
            branch_name, previous = self.prefix_steps[name]
            branch = decoder.branches[branch_name]
            if previous is None:
                prefix = branch.start_prefix(context)
            else:
                teacher = self._teacher(
                    decision.values.get(previous),
                    support.get(previous),
                    context,
                    statistics.get(previous),
                )
                prefix = branch.append_prefix(prefixes[branch_name], previous, teacher)
            prefixes[branch_name] = prefix
            yield name, branch.decode_prefix(prefix, (name,))[name]

    @staticmethod
    def _teacher(value, support, context, stats):
        if value is None:
            dtype = torch.long if support is not None else torch.float32
            return context.new_zeros(context.shape[:1], dtype=dtype)
        if support is not None:
            # Keep the executed prefix even when the selected history slot is padding.
            return support[value.long()].to(context.device)
        teacher = normalize_values(value, stats) if stats is not None else value
        return teacher.float().to(context.device).expand(context.shape[0])

    def indices(self, device):
        # The shared network can move independently of its policy view.
        if device not in self._indices:
            # Replay autograd can reuse indices first materialized in inference.
            with torch.inference_mode(False):
                self._indices[device] = self.build_indices(device)
        return self._indices[device]

    def build_indices(self, device):
        support = {
            name: torch.tensor(field.support, dtype=torch.long, device=device)
            for name, field in self.fields.items()
            if field.support
        }
        activity = {
            name: {
                parent: torch.tensor(
                    values,
                    device=device,
                    dtype=torch.long
                    if self.fields[parent].spec.type == "categorical"
                    else torch.float64,
                )
                for parent, values in field.activity.items()
            }
            for name, field in self.fields.items()
            if field.activity
        }
        return support, activity
