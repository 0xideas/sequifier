"""Joint sampling and recorded-prefix scoring over existing model decoders."""

from collections.abc import Mapping
from dataclasses import dataclass

import torch
from torch import Tensor

from sequifier.io.actions import stack_action_fields
from sequifier.io.preprocessing import denormalize_values
from sequifier.model.prediction_distribution import RealPredictionDistribution
from sequifier.rl.action_plan import ActionDecision, ActionExecutionPlan
from sequifier.rl.distributions import CategoricalActionDistribution


@dataclass(frozen=True)
class ScoredSelection:
    decision: ActionDecision
    log_prob: Tensor
    probabilities: dict[str, Tensor]
    _plan: ActionExecutionPlan

    @property
    def actions(self) -> dict[str, Tensor]:
        return self._plan.to_record(self.decision)


class JointActionDistribution:
    """The model owns all weights; this object owns one encoded input window."""

    def __init__(
        self,
        actor,
        inputs,
        *,
        _encoded=None,
        input_encoding=None,
        exporting=False,
        positions=None,
    ):
        # Tensor validity is checked by the graph publisher and inference boundary.
        self.validate = not exporting
        self.actor = actor
        if _encoded is None:
            if input_encoding is None:
                self.features, self.metadata = actor.model_inputs(inputs)
            else:
                self.features, self.metadata = actor.model_inputs(
                    inputs, input_encoding=input_encoding
                )
            self.representation = None
        else:
            self.features, self.metadata, self.representation = _encoded
        self.plan = actor.action_plan
        self.route = actor.network.resolve_interface(actor.interface_name)
        self.decoder = self.route.decoder
        self.positions = positions
        self.group_state = None
        mask = self.metadata["attention_valid_mask"]
        if self.route.horizontal is not None:
            if positions is None:
                rows = torch.arange(mask.shape[0], device=mask.device)
                steps = torch.full_like(rows, mask.shape[1] + self.plan.position)
            else:
                rows, steps = positions
            self.group_state, self.context = actor.network.group_contexts(
                self.features,
                self.metadata,
                interface_name=actor.interface_name,
                rows=rows,
                steps=steps,
            )
            self.valid = mask[rows, steps]
        else:
            if self.representation is None:
                self.representation = actor.network.encode(
                    self.features, self.metadata, interface_name=actor.interface_name
                )
            self.context, self.valid = self._decision_context(mask, positions)
        self.batch = self.context.shape[0]
        self.support, self.activity = (
            self.plan.build_indices(self.context.device)
            if exporting
            else self.plan.indices(self.context.device)
        )
        interface = actor.interface
        self.statistics = (
            interface.selected_columns_statistics
            if interface.normalize_real_columns
            else {}
        )

    def _decision_context(self, mask, positions):
        assert self.representation is not None
        if positions is None:
            end = self.representation.shape[1] + self.plan.position + 1
            start = end - self.route.decoding_support
            if start < 0:
                raise ValueError(
                    "decision_position lies outside the source decoder output"
                )
            context = self.route.decoder_input(self.representation[:, start:end])[:, 0]
            return context, mask[:, self.plan.position]
        rows, steps = positions
        contexts = self.route.decoder_input(self.representation)
        return contexts[rows, steps - self.route.decoding_support + 1], mask[
            rows, steps
        ]

    def row(self, index):
        """Select one decision independently of other rows' action RNG."""
        if not 0 <= index < self.batch:
            raise IndexError("joint-distribution row is outside the batch")
        selected = slice(index, index + 1)
        positions = None
        if self.positions is not None:
            rows, steps = self.positions
            selected = rows[selected]
            positions = (torch.zeros_like(selected), steps[index : index + 1])
        return type(self)(
            self.actor,
            None,
            _encoded=(
                {key: value[selected] for key, value in self.features.items()},
                {key: value[selected] for key, value in self.metadata.items()},
                self.representation[selected]
                if self.representation is not None
                else None,
            ),
            positions=positions,
        )

    def field_distributions(self, decision: ActionDecision, *, categorical_only=False):
        # A fresh prefix for every sample or replay. Selection fills in decision
        # as we yield fields; replay supplies the complete recorded action.
        state, context = self.group_state, self.context
        for group in range(len(self.plan.groups)):
            for name, output in self.plan.outputs(
                self.decoder,
                context,
                self.valid,
                self.statistics,
                decision,
                self.support,
                group=group,
            ):
                if not categorical_only or name in self.support:
                    yield name, self._field(name, output)
            if group < len(self.plan.feedback):
                values = self.plan.group_inputs(
                    group, decision, self.actor.interface, self.statistics
                )
                state, context = self.actor.network.advance_group(state, group, values)

    def _field(self, name, output):
        field = self.plan.fields[name].spec
        output = self.decoder.resolve_target(name, output)
        if field.type == "categorical":
            return CategoricalActionDistribution(
                output.index_select(-1, self.support[name]), validate=self.validate
            )
        location = self._real_location(name, output, field)
        scale = (
            self.route.prediction_scale(name)
            if field.scale == "model"
            else field.scale.fixed
        )
        return RealPredictionDistribution(
            location, scale, field, validate=self.validate
        )

    def _real_location(self, name, output, field):
        location = output.squeeze(-1)
        if field.location_space == "target" and name in self.statistics:
            return denormalize_values(location, self.statistics[name])
        return location

    def active_mask(self, name, decision: ActionDecision):
        active = None
        for predecessor, allowed in self.activity.get(name, {}).items():
            if predecessor not in decision.values:
                raise ValueError(
                    "conditional activity requires a preceding action field"
                )
            matches = (decision.values[predecessor][:, None] == allowed).any(dim=-1)
            active = matches if active is None else active & matches
        return active

    def _select(self, deterministic, generator):
        decision, fields = ActionDecision(), {}
        for name, distribution in self.field_distributions(decision):
            value = (
                distribution.mode() if deterministic else distribution.sample(generator)
            )
            field = self.plan.fields[name]
            active = self.active_mask(name, decision)
            decision.values[name] = (
                value
                if active is None
                else torch.where(active, value, value.new_tensor(field.inactive))
            )
            if isinstance(distribution, RealPredictionDistribution):
                decision.latents[name] = (
                    distribution.location
                    if deterministic
                    else distribution.sampled_latent
                )
                decision.components[name] = (
                    torch.full_like(value, -1, dtype=torch.long)
                    if deterministic
                    else distribution.sampled_component
                )
            fields[name] = distribution, active
        return decision, fields

    def select_decision(self, deterministic, generator) -> ActionDecision:
        # Validate independent coordinates together. Sampling retains its field
        # order so that generator streams and conditional decisions are unchanged.
        field = self.plan.shared_real_field
        if deterministic and field is not None:
            distribution = self._shared_real_distribution(
                ActionDecision(), field, self.plan.order
            )
            values = distribution.mode()

            def unpack(tensor):
                return dict(zip(self.plan.order, tensor.unbind(-1), strict=True))

            return ActionDecision(
                values=unpack(values),
                latents=unpack(distribution.location),
                components=unpack(torch.full_like(values, -1, dtype=torch.long)),
            )
        decision, _ = self._select(deterministic, generator)
        return decision

    def regression_predictions(self, names):
        """Return deployed coordinates in loss order, without packing replay data."""
        field = self.plan.shared_real_field
        if field is not None:
            return self._shared_real_distribution(ActionDecision(), field, names).mode()
        # Conditional actions must see the preceding deployed values.
        decision = self.select_decision(True, None)
        return stack_action_fields(decision.values, names)

    def select(self, deterministic, generator):
        return self.plan.to_record(self.select_decision(deterministic, generator))

    def select_and_score(
        self, deterministic, generator, *, include_probabilities=False
    ):
        """Score the selected action with the distributions used to select it."""
        decision, fields = self._select(deterministic, generator)
        return ScoredSelection(
            decision,
            self._score(decision, fields.items()),
            self.field_probabilities(fields) if include_probabilities else {},
            self.plan,
        )

    def sample(self, generator=None):
        return self.select(False, generator)

    def mode(self):
        return self.select(True, None)

    def _score(self, decision: ActionDecision, fields, details=None):
        score = self.context.new_zeros(
            self.batch,
            dtype=torch.float32 if self.context.device.type == "mps" else torch.float64,
        )
        for name, (distribution, active) in fields:
            part = self.field_log_prob(name, distribution, decision, active)
            if details is not None:
                mode = distribution.mode() if name in self.support else None
                details[name] = (part, mode)
            score = score + part
        return score.float()

    def field_log_prob(self, name, distribution, decision, active, valid=None):
        field = self.plan.fields[name]
        value = decision.values[name]
        if active is not None:
            invalid = (value != field.inactive) & ~active
            if (invalid if valid is None else invalid & valid).any():
                raise ValueError(f"{name}: inactive action differs from its point mass")
        if valid is not None:
            active = valid if active is None else active & valid
        return self._masked_log_prob(
            distribution,
            value,
            decision.latents.get(name),
            decision.components.get(name),
            active,
            valid is not None,
        )

    @staticmethod
    def _masked_log_prob(distribution, value, latent, component, active, padded):
        if active is not None:
            value = torch.where(active, value, distribution.mode().detach())
        if isinstance(distribution, RealPredictionDistribution):
            if active is not None:
                if padded and latent is None:
                    latent = torch.full_like(value, torch.nan)
                if latent is not None:
                    latent = torch.where(active, latent, distribution.location.detach())
                if component is not None:
                    component = torch.where(active, component, -1)
            log_prob = distribution.log_prob(value, latent=latent, component=component)
        else:
            log_prob = distribution.log_prob(value)
        return log_prob if active is None else torch.where(active, log_prob, 0.0)

    def _decision(
        self, actions: ActionDecision | Mapping[str, Tensor]
    ) -> ActionDecision:
        if isinstance(actions, ActionDecision):
            return actions
        if isinstance(actions, Mapping):
            return self.plan.from_record(actions)
        raise ValueError("joint likelihood requires named action fields")

    def _shared_real_distribution(self, decision, field, names):
        outputs = self.plan.outputs(
            self.decoder,
            self.context,
            self.valid,
            self.statistics,
            decision,
            self.support,
        )
        locations = {}
        for name, output in outputs:
            output = self.decoder.resolve_target(name, output)
            locations[name] = self._real_location(name, output, field)
        if field.scale == "model":
            scales = [
                torch.as_tensor(
                    self.route.prediction_scale(name), device=self.context.device
                ).reshape(())
                for name in names
            ]
            scale = torch.stack(scales)
        else:
            scale = field.scale.fixed
        return RealPredictionDistribution(
            stack_action_fields(locations, names),
            scale,
            field,
            validate=self.validate,
        )

    def _shared_real_parts(self, decision, field, names, valid=None):
        distribution = self._shared_real_distribution(decision, field, names)
        values = stack_action_fields(decision.values, names)
        latents = (
            stack_action_fields(decision.latents, names) if decision.latents else None
        )
        components = (
            stack_action_fields(decision.components, names)
            if decision.components
            else None
        )
        return self._masked_log_prob(
            distribution, values, latents, components, valid, valid is not None
        )

    def _shared_field(self, decision):
        for auxiliary in (decision.latents, decision.components):
            if auxiliary and auxiliary.keys() != decision.values.keys():
                return None
        return self.plan.shared_real_field

    def horizon_log_probs(self, decision, names, valid):
        """Score padded actions, respecting conditional and autoregressive order."""
        field = self._shared_field(decision)
        if field is not None:
            return self._shared_real_parts(decision, field, names, valid), {}

        masks = dict(zip(names, valid.unbind(-1), strict=True))
        parts, modes = {}, {}
        for name, distribution in self.field_distributions(decision):
            parts[name] = self.field_log_prob(
                name,
                distribution,
                decision,
                self.active_mask(name, decision),
                masks[name],
            )
            if name in self.support:
                modes[name] = distribution.mode()
        return stack_action_fields(parts, names), modes

    def log_prob(self, actions: ActionDecision | Mapping[str, Tensor], *, details=None):
        decision = self._decision(actions)
        if self.plan.fields.keys() - decision.values.keys():
            raise ValueError("joint likelihood requires every action field")
        if decision.values.keys() - self.plan.fields.keys():
            raise ValueError("joint action contains unknown fields")
        for name in self.plan.order:
            if decision.values[name].shape != (self.batch,):
                raise ValueError(f"{name}: expected one action per decision")
        field = self._shared_field(decision)
        if field is not None:
            names = self.plan.order
            parts = self._shared_real_parts(decision, field, names)
            if details is not None:
                details.update(
                    (name, (part, None))
                    for name, part in zip(names, parts.unbind(-1), strict=True)
                )
            return parts.sum(-1).float()
        # Validate each recorded value before it enters the next group's input.
        fields = (
            (name, (distribution, self.active_mask(name, decision)))
            for name, distribution in self.field_distributions(decision)
        )
        return self._score(decision, fields, details)

    def field_probabilities(self, fields):
        result = {}
        for name in self.plan.action_names:
            if name not in fields:
                continue
            distribution, active = fields[name]
            if isinstance(distribution, CategoricalActionDistribution):
                probabilities = distribution.distribution.probs
                if active is not None:
                    point = torch.zeros_like(probabilities)
                    point[:, self.plan.fields[name].inactive] = 1
                    probabilities = torch.where(active[:, None], probabilities, point)
                result[name] = probabilities
        return result

    def categorical_probabilities(self, actions):
        """Per-field conditional probabilities at the supplied action prefix."""
        decision = self._decision(actions)
        return self.field_probabilities(
            {
                name: (distribution, self.active_mask(name, decision))
                for name, distribution in self.field_distributions(
                    decision, categorical_only=True
                )
            }
        )

    @property
    def entropy_is_exact(self):
        return self.plan.entropy_is_exact

    def entropy(self, generator=None):
        if self.entropy_is_exact:
            return (
                torch.stack(
                    [
                        distribution.entropy()
                        for _, distribution in self.field_distributions(
                            ActionDecision()
                        )
                    ]
                )
                .sum(dim=0)
                .float()
            )
        # Sampled actions are detached. The score-function surrogate includes
        # the likelihood of the sampled prefixes.
        logp = self.select_and_score(False, generator).log_prob
        surrogate = -(logp.detach() + 1) * logp
        return -logp.detach() + surrogate - surrogate.detach()

    def kl(self, reference, generator=None):
        if self.actor.config.actions != reference.actor.config.actions:
            raise ValueError(
                "KL requires matching action measures and physical transforms"
            )
        if (
            not self.plan.has_autoregression
            and not reference.plan.has_autoregression
            and not self.activity
        ):
            current = dict(self.field_distributions(ActionDecision()))
            frozen = dict(reference.field_distributions(ActionDecision()))
            values = []
            for name, field in self.actor.config.actions.items():
                p, q = current[name], frozen[name]
                if isinstance(p, CategoricalActionDistribution) and isinstance(
                    q, CategoricalActionDistribution
                ):
                    values.append(
                        torch.distributions.kl_divergence(
                            p.distribution, q.distribution
                        )
                    )
                else:
                    if not isinstance(p, RealPredictionDistribution) or not isinstance(
                        q, RealPredictionDistribution
                    ):
                        raise ValueError("reference distribution families differ")
                    values.append(
                        (1 - sum(field.atoms.values()))
                        * torch.distributions.kl_divergence(p.normal, q.normal)
                    )
            return torch.stack(values).sum(dim=0).float()
        selected = self.select_and_score(False, generator)
        delta = selected.log_prob - reference.log_prob(selected.decision)
        surrogate = (delta.detach() + 1) * selected.log_prob
        return delta.detach() + surrogate - surrogate.detach()

    def domain_actions(self, actions):
        decision = self._decision(actions).cpu()
        return [self.plan.domain_action(decision, i) for i in range(self.batch)]
