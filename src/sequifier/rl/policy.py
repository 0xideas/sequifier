"""Policy alignment adapter over Sequifier's configurable model system."""

from __future__ import annotations

from collections.abc import Mapping
from functools import cached_property
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn

from sequifier.config.policy_config import ResolvedPolicyBinding
from sequifier.io.batch import SequifierInputs
from sequifier.io.policy_materialization import PolicyInputEncoder
from sequifier.io.preprocessing import normalization_statistics
from sequifier.io.tensors import TensorChecks
from sequifier.model.execution import ModelExecution
from sequifier.model.prediction_distribution import PredictionScales
from sequifier.rl.action_plan import ActionDecision, ActionExecutionPlan
from sequifier.rl.attachment import resolve_action_ids
from sequifier.rl.joint_distribution import JointActionDistribution

if TYPE_CHECKING:
    from sequifier.model.network import ComposableTransformerNetwork


class ExecutablePolicy(nn.Module):
    """Shared input contract for native and exported policy execution."""

    supports_entropy = True
    execution_config: ModelExecution
    interface_name: str
    config: ResolvedPolicyBinding

    @property
    def interface(self):
        return self.execution_config.interface(self.interface_name)

    @property
    def units(self) -> dict[str, str]:
        return self.config.units

    @cached_property
    def input_encoder(self):
        return PolicyInputEncoder(self.config)

    def model_inputs(
        self, inputs: SequifierInputs, *, input_encoding=None
    ) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
        """Encode raw real values and fitted categorical IDs without mutating inputs.

        ModelEncodedPolicyInputs and explicit input_encoding="model" tensors
        already carry normalized, masked features in the model's vocabulary.
        """
        checks = TensorChecks()
        self.validate_inputs(inputs, checks=checks)
        encoded = self.input_encoder.encode(
            inputs, input_encoding=input_encoding, checks=checks
        )
        checks.validate()
        return encoded.inputs, encoded.metadata

    def validate_inputs(
        self, inputs: SequifierInputs, *, checks: TensorChecks | None = None
    ) -> None:
        schema = self.config.input_schema
        assert schema is not None
        expected = {item.key for item in schema.inputs if item.role != "metadata"}
        if set(inputs.inputs) != expected:
            raise ValueError(
                "policy inputs must match the persisted named feature schema"
            )
        mask = inputs.attention_valid_mask
        if (
            mask.ndim != 2
            or mask.dtype != torch.bool
            or mask.shape[1] != self.config.context_length
            or mask.shape[0] < 1
        ):
            raise ValueError(
                "policy attention masks must be bool [batch, context_length]"
            )
        pending = checks or TensorChecks()
        valid = mask[:, -1].all()
        if mask.size(1) > 1:
            valid = valid & ~(mask[:, :-1] & ~mask[:, 1:]).any()
        pending.require(
            valid, "policy histories require left padding followed by valid positions"
        )
        schema.validate(inputs.inputs, inputs.metadata, checks=pending)
        if checks is None:
            pending.validate()
        if any(
            value.device != self.device
            for value in [*inputs.inputs.values(), *inputs.metadata.values()]
        ):
            raise ValueError("policy features and masks must be on the model device")
        return


class Policy(ExecutablePolicy):
    """A convenience view; the network owns all trainable weights and execution."""

    config: ResolvedPolicyBinding
    execution_config: ModelExecution
    interface_name: str
    network: ComposableTransformerNetwork
    transfer_report: dict | None
    ppo_policy_version: int = 0
    grpo_policy_version: int = 0

    def __init__(self):
        super().__init__()
        self.transfer_report = None
        self.role_call = None

    @classmethod
    def from_network(cls, network, execution_config, binding: ResolvedPolicyBinding):
        policy = cls()
        policy.config = binding
        policy.execution_config = execution_config
        policy.interface_name = binding.interface_name
        policy.network = network
        policy._resolve_actions()
        return policy

    @property
    def device(self) -> torch.device:
        if self.role_call is not None:
            return self.role_call.device
        return next(self.network.parameters()).device

    @property
    def backbone(self):
        return self.network.backbone

    def _resolve_actions(self):
        route = self.network.resolve_interface(self.interface_name)
        self.action_plan = ActionExecutionPlan(
            self, route.require_decoder(), horizontal=route.horizontal
        )
        self.action_order = self.action_plan.order
        self.autoregressive_actions = self.action_plan.has_autoregression
        if route.prediction_scales is None:
            route.prediction_scales = PredictionScales(
                self.interface.prediction_distributions
            ).to(self.device)
        else:
            route.prediction_scales.ensure_fields(
                self.interface.prediction_distributions
            )
            route.prediction_scales.to(self.device)

    def action_decoder_ids(self, name):
        return resolve_action_ids(self.interface, name, self.config.actions[name])

    def set_normalization_statistics(
        self, statistics: Mapping[str, Mapping[str, float]]
    ) -> None:
        self.interface.selected_columns_statistics = (
            normalization_statistics(statistics)
            if self.interface.normalize_real_columns
            else {name: dict(values) for name, values in statistics.items()}
        )
        # The encoder also caches feedback reset values in model units.
        self.__dict__.pop("input_encoder", None)

    def forward(self, inputs: SequifierInputs) -> Tensor | dict[str, Tensor]:
        return self.prepared_logits(*self.model_inputs(inputs))

    def prepared_logits(self, features, metadata) -> Tensor | dict[str, Tensor]:
        """Execute features already checked and normalized by model_inputs."""
        outputs = self.network(
            features, metadata, interface_name=self.interface_name
        ).logits
        return {
            name: value.masked_fill(
                ~metadata["attention_valid_mask"][:, -value.shape[1] :, None], 0.0
            )
            for name, value in outputs.items()
        }

    def distribution(
        self, inputs: SequifierInputs, *, input_encoding=None, positions=None
    ) -> JointActionDistribution:
        return JointActionDistribution(
            self, inputs, input_encoding=input_encoding, positions=positions
        )

    def predict_actions(self, inputs, deterministic, generator, *, probabilities):
        distribution = self.distribution(inputs)
        if probabilities:
            selected = distribution.select_and_score(
                deterministic, generator, include_probabilities=True
            )
            return (
                distribution.domain_actions(selected.decision),
                selected.log_prob,
                selected.probabilities,
            )
        decision = distribution.select_decision(deterministic, generator)
        return distribution.domain_actions(decision), None, {}

    def action_scores(
        self,
        inputs,
        actions=None,
        *,
        deterministic=False,
        generator=None,
        entropy=False,
        positions=None,
    ):
        if self.role_call is not None:
            return self.role_call(
                inputs,
                actions,
                deterministic=deterministic,
                generator=generator,
                entropy=entropy,
                positions=positions,
            )
        return self.score_distribution(
            inputs,
            actions,
            deterministic=deterministic,
            generator=generator,
            entropy=entropy,
            positions=positions,
        )

    def score_distribution(
        self,
        inputs,
        actions=None,
        *,
        deterministic=False,
        generator=None,
        entropy=False,
        positions=None,
    ):
        distribution = self.distribution(inputs, positions=positions)
        if actions is None:
            selection = distribution.select_and_score(
                deterministic, generator, entropy=entropy
            )
            return selection.actions, selection.log_prob, selection.entropy
        score, estimate = distribution.score_actions(
            actions, entropy=entropy, generator=generator
        )
        return {}, score, estimate

    def act(self, inputs: SequifierInputs, *, deterministic: bool, generator):
        record, score, _ = self.action_scores(
            inputs, deterministic=deterministic, generator=generator
        )
        return record, score

    def evaluate_actions(
        self,
        inputs: SequifierInputs,
        actions: ActionDecision | Mapping[str, Tensor],
        *,
        positions=None,
    ) -> Tensor:
        return self.action_scores(inputs, actions, positions=positions)[1]
