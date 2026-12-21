"""Joint sampling and recorded-prefix scoring over existing model decoders."""

from collections.abc import Mapping
from dataclasses import dataclass

import torch
from torch import Tensor

from sequifier.io.actions import action_device, stack_action_fields
from sequifier.io.preprocessing import denormalize_values
from sequifier.io.tensors import transfer_tensor
from sequifier.model.prediction_distribution import RealPredictionDistribution
from sequifier.rl.action_plan import ActionDecision, ActionExecutionPlan
from sequifier.rl.distributions import CategoricalActionDistribution


@dataclass(frozen=True)
class ScoredSelection:
    decision: ActionDecision
    log_prob: Tensor
    probabilities: dict[str, Tensor]
    _plan: ActionExecutionPlan
    entropy: Tensor | None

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
        if self.route.horizontal is not None:
            if positions is None:
                mask = self.metadata["attention_valid_mask"]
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
        else:
            if self.representation is None:
                self.representation = actor.network.encode(
                    self.features, self.metadata, interface_name=actor.interface_name
                )
            self.context = self._decision_context(positions)
        self.batch = self.context.shape[0]
        self.action_device = action_device(
            self.context.device, real=bool(self.plan.record_layout.latents)
        )
        self.support, self.activity = (
            self.plan.build_indices(self.action_device)
            if exporting
            else self.plan.indices(self.action_device)
        )
        interface = actor.interface
        self.statistics = (
            interface.selected_columns_statistics
            if interface.normalize_real_columns
            else {}
        )

    def _decision_context(self, positions):
        assert self.representation is not None
        if positions is None:
            end = self.representation.shape[1] + self.plan.position + 1
            start = end - self.route.decoding_support
            if start < 0:
                raise ValueError(
                    "decision_position lies outside the source decoder output"
                )
            return self.route.decoder_input(self.representation[:, start:end])[:, 0]
        rows, steps = positions
        contexts = self.route.decoder_input(self.representation)
        return contexts[rows, steps - self.route.decoding_support + 1]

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

    def _outputs(self, decision, context, group=0):
        return self.plan.outputs(
            self.decoder,
            context,
            self.statistics,
            decision,
            self.support,
            group=group,
        )

    def field_distributions(self, decision: ActionDecision, *, categorical_only=False):
        # A fresh prefix for every sample or replay. Selection fills in decision
        # as we yield fields; replay supplies the complete recorded action.
        state, context = self.group_state, self.context
        for group in range(len(self.plan.groups)):
            for name, output in self._outputs(decision, context, group):
                if not categorical_only or name in self.support:
                    yield name, self._field(name, output)
            if group < len(self.plan.feedback):
                values = self.plan.group_inputs(
                    group, decision, self.actor.interface, self.statistics
                )
                if self.action_device != context.device:
                    values = {
                        name: transfer_tensor(value, context.device)
                        for name, value in values.items()
                    }
                state, context = self.actor.network.advance_group(state, group, values)

    def _resolved_target(self, name, output):
        return self.decoder.resolve_target(name, output).to(self.action_device)

    def _field(self, name, output):
        field = self.plan.fields[name].spec
        output = self._resolved_target(name, output)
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

    def _selection_fields(self, decision, batches, deterministic):
        if not self.plan.categorical_groups:
            for name, distribution in self.field_distributions(decision):
                batches.append(((name,), distribution))
                yield name, distribution
            return

        # Only the random draws must follow policy order. Compute modes or
        # probabilities together, then draw from each field's view in turn.
        fields = {}
        for names, distribution in self._scoring_distributions(
            decision, self.plan.order
        ):
            batches.append((names, distribution))
            if len(names) == 1:
                fields[names[0]] = distribution
            else:
                assert isinstance(distribution, CategoricalActionDistribution)
                values = (
                    distribution.mode()
                    if deterministic
                    else distribution.distribution.probs
                )
                fields.update(zip(names, values.unbind(1), strict=True))
        for name in self.plan.order:
            yield name, fields[name]

    def _select(self, deterministic, generator):
        decision, batches = ActionDecision(), []
        for name, distribution in self._selection_fields(
            decision, batches, deterministic
        ):
            if isinstance(distribution, Tensor):
                decision.values[name] = (
                    distribution
                    if deterministic
                    else CategoricalActionDistribution.sample_probabilities(
                        distribution, generator
                    )
                )
                continue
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
        return decision, batches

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

    def regression_predictions(self, names, *, checks=None):
        """Return deployed coordinates in loss order, without packing replay data."""
        field = self.plan.shared_real_field
        if field is not None:
            # With no bounds the mode is the location. A fixed scale is already
            # validated by the policy config and never enters the objective.
            if field.lower is None and field.upper is None and field.scale != "model":
                locations = self._shared_real_locations(ActionDecision(), field, names)
                locations = locations.double()
                if self.validate:
                    finite = torch.isfinite(locations).all()
                    if checks is not None:
                        checks.append(finite)
                    elif not finite:
                        raise ValueError("real prediction locations must be finite")
                return locations
            return self._shared_real_distribution(ActionDecision(), field, names).mode()
        # Conditional actions must see the preceding deployed values.
        decision = self.select_decision(True, None)
        return stack_action_fields(decision.values, names)

    def select(self, deterministic, generator):
        return self.plan.to_record(self.select_decision(deterministic, generator))

    def select_and_score(
        self, deterministic, generator, *, include_probabilities=False, entropy=False
    ):
        """Score the selected action with the distributions used to select it."""
        decision, batches = self._select(deterministic, generator)
        score, estimate = self._score(decision, batches, entropy, generator)
        return ScoredSelection(
            decision,
            score,
            self.field_probabilities(decision, batches)
            if include_probabilities
            else {},
            self.plan,
            estimate,
        )

    def sample(self, generator=None):
        return self.select(False, generator)

    def mode(self):
        return self.select(True, None)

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
        )

    @staticmethod
    def _masked_log_prob(distribution, value, latent, component, active):
        if isinstance(distribution, RealPredictionDistribution):
            if active is not None:
                # The transformed location can round to an endpoint. Keep its
                # latent for inactive or padded rows so it never needs inversion.
                value = torch.where(active, value, distribution.mode().detach())
                latent = torch.where(
                    active,
                    latent if latent is not None else torch.nan,
                    distribution.location.detach(),
                )
                if component is not None:
                    component = torch.where(active, component, -1)
            log_prob = distribution.log_prob(value, latent=latent, component=component)
        else:
            if active is not None:
                value = value.masked_fill(~active, 0)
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

    def _shared_real_locations(self, decision, field, names):
        locations = {}
        for name, output in self._outputs(decision, self.context):
            output = self._resolved_target(name, output)
            locations[name] = self._real_location(name, output, field)
        return stack_action_fields(locations, names)

    def _shared_real_distribution(self, decision, field, names):
        locations = self._shared_real_locations(decision, field, names)
        if field.scale == "model":
            scales = [
                torch.as_tensor(
                    self.route.prediction_scale(name), device=self.action_device
                ).reshape(())
                for name in names
            ]
            scale = torch.stack(scales)
        else:
            scale = field.scale.fixed
        return RealPredictionDistribution(
            locations, scale, field, validate=self.validate
        )

    def _batch_log_probs(self, decision, distribution, names, valid):
        if len(names) == 1:
            name = names[0]
            return self.field_log_prob(
                name,
                distribution,
                decision,
                self.active_mask(name, decision),
                valid.squeeze(-1) if valid is not None else None,
            ).unsqueeze(-1)
        values = stack_action_fields(decision.values, names)
        if isinstance(distribution, CategoricalActionDistribution):
            # Stacking mixed integer types would silently promote malformed IDs.
            if any(decision.values[name].dtype != torch.int64 for name in names):
                raise ValueError("categorical action IDs must be int64")
            return self._masked_log_prob(distribution, values, None, None, valid)
        latents = (
            stack_action_fields(decision.latents, names) if decision.latents else None
        )
        components = (
            stack_action_fields(decision.components, names)
            if decision.components
            else None
        )
        return self._masked_log_prob(distribution, values, latents, components, valid)

    def _shared_field(self, decision):
        for auxiliary in (decision.latents, decision.components):
            if auxiliary and auxiliary.keys() != decision.values.keys():
                return None
        return self.plan.shared_real_field

    def _scoring_distributions(self, decision, names):
        """Group independent fields, leaving conditional prefixes in execution order."""
        field = self._shared_field(decision)
        if field is not None:
            yield names, self._shared_real_distribution(decision, field, names)
            return
        if not self.plan.categorical_groups:
            for name, distribution in self.field_distributions(decision):
                yield (name,), distribution
            return

        outputs = dict(self._outputs(decision, self.context))
        for group in self.plan.categorical_groups:
            logits = [
                self._resolved_target(name, outputs.pop(name)).index_select(
                    -1, self.support[name]
                )
                for name in group
            ]
            packed = torch.stack(logits, dim=1)
            yield group, CategoricalActionDistribution(packed, validate=self.validate)
        for name, output in outputs.items():
            yield (name,), self._field(name, output)

    def _parts(self, decision, batches, names, *, valid=None, modes=None):
        parts = {}
        masks = None
        for group, distribution in batches:
            if (
                isinstance(distribution, CategoricalActionDistribution)
                and modes is not None
            ):
                values = distribution.mode().reshape(self.batch, len(group))
                modes.update(zip(group, values.unbind(-1), strict=True))
            if group == names:
                return self._batch_log_probs(decision, distribution, group, valid)
            mask = None
            if valid is not None:
                if masks is None:
                    masks = dict(zip(names, valid.unbind(-1), strict=True))
                mask = (
                    masks[group[0]].unsqueeze(-1)
                    if len(group) == 1
                    else stack_action_fields(masks, group)
                )
            scores = self._batch_log_probs(decision, distribution, group, mask)
            parts.update(zip(group, scores.unbind(-1), strict=True))
        return stack_action_fields(parts, names)

    def horizon_log_probs(self, decision, names, valid):
        """Score padded actions, respecting conditional and autoregressive order."""
        modes = {}
        batches = self._scoring_distributions(decision, names)
        parts = self._parts(decision, batches, names, valid=valid, modes=modes)
        return parts, modes

    def log_prob(self, actions: ActionDecision | Mapping[str, Tensor], *, details=None):
        return self.score_actions(actions, details=details)[0]

    def _replay(self, actions):
        decision = self._decision(actions)
        if self.plan.fields.keys() - decision.values.keys():
            raise ValueError("joint likelihood requires every action field")
        if decision.values.keys() - self.plan.fields.keys():
            raise ValueError("joint action contains unknown fields")
        for name in self.plan.order:
            if decision.values[name].shape != (self.batch,):
                raise ValueError(f"{name}: expected one action per decision")
        return decision, self._scoring_distributions(decision, self.plan.order)

    def action_log_probs(self, actions):
        """Return recorded log likelihoods before joint reduction and float32 output."""
        decision, batches = self._replay(actions)
        return self._parts(decision, batches, self.plan.order)

    def score_actions(self, actions, *, details=None, entropy=False, generator=None):
        """Replay a recorded decision and reuse its distributions for exact entropy."""
        decision, batches = self._replay(actions)
        return self._score(decision, batches, entropy, generator, details)

    def _score(self, decision, batches, entropy, generator, details=None):
        if entropy and self.entropy_is_exact:
            batches = tuple(batches)
        names = self.plan.order
        modes = {} if details is not None else None
        parts = self._parts(decision, batches, names, modes=modes)
        if details is not None and modes is not None:
            details.update(
                (name, (part, modes.get(name)))
                for name, part in zip(names, parts.unbind(-1), strict=True)
            )
        estimate = None
        if entropy:
            estimate = (
                self._exact_entropy(batches)
                if self.entropy_is_exact
                else self.entropy(generator)
            )
        dtype = torch.float32 if self.action_device.type == "mps" else torch.float64
        score = parts.sum(-1, dtype=dtype).float()
        return score.to(self.context.device), estimate

    def field_probabilities(self, decision, batches):
        result = {}
        for names, distribution in batches:
            if not isinstance(distribution, CategoricalActionDistribution):
                continue
            probabilities = distribution.distribution.probs
            if len(names) > 1:
                result.update(zip(names, probabilities.unbind(1), strict=True))
                continue
            name = names[0]
            active = self.active_mask(name, decision)
            if active is not None:
                point = torch.zeros_like(probabilities)
                point[:, self.plan.fields[name].inactive] = 1
                probabilities = torch.where(active[:, None], probabilities, point)
            result[name] = probabilities
        return {name: result[name] for name in self.plan.action_names if name in result}

    def categorical_probabilities(self, actions):
        """Per-field conditional probabilities at the supplied action prefix."""
        decision = self._decision(actions)
        batches = (
            ((name,), distribution)
            for name, distribution in self.field_distributions(
                decision, categorical_only=True
            )
        )
        return self.field_probabilities(decision, batches)

    @property
    def entropy_is_exact(self):
        return self.plan.entropy_is_exact

    def _exact_entropy(self, batches):
        terms = [
            distribution.entropy().reshape(self.batch, len(names))
            for names, distribution in batches
        ]
        return torch.cat(terms, -1).sum(-1).float().to(self.context.device)

    def entropy(self, generator=None):
        if self.entropy_is_exact:
            return self._exact_entropy(
                self._scoring_distributions(ActionDecision(), self.plan.order)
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
            return torch.stack(values).sum(dim=0).float().to(self.context.device)
        selected = self.select_and_score(False, generator)
        delta = selected.log_prob - reference.log_prob(selected.decision)
        surrogate = (delta.detach() + 1) * selected.log_prob
        return delta.detach() + surrogate - surrogate.detach()

    def domain_actions(self, actions):
        decision = self._decision(actions).cpu()
        return [self.plan.domain_action(decision, i) for i in range(self.batch)]
