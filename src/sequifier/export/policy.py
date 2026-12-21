"""Portable action selection over the policy's existing decoder and binding."""

import json
import math

import torch
from torch import nn

from sequifier.artifacts.model_export import onnx_model_config
from sequifier.contract_versions import ContractVersions
from sequifier.diagnostics import InputError
from sequifier.export.onnx import OnnxModelExporter
from sequifier.io.batch import SequifierInputs
from sequifier.model.execution_schema import (
    MODEL_CONFIG_KEY,
    POLICY_GRAPH_KEY,
    policy_graph_schema,
)
from sequifier.model.prediction_distribution import RealPredictionDistribution
from sequifier.rl.action_plan import ActionDecision
from sequifier.rl.checkpoint import load_policy
from sequifier.rl.joint_distribution import JointActionDistribution
from sequifier.rl.onnx_policy import unpack_policy_outputs


def _real_selection(distribution, stochastic, uniform, normal):
    noise = torch.where(stochastic, normal, 0.0)
    choice = torch.where(stochastic, uniform, -1.0)
    value, latent, component = distribution.select_from_noise(noise, choice)
    log_prob = distribution.continuous_log_prob(latent)
    for atom_index, (_, probability) in enumerate(
        sorted(distribution.field.atoms.items())
    ):
        log_prob = torch.where(component == atom_index, math.log(probability), log_prob)
    return value, latent, component, log_prob


def _categorical_selection(distribution, stochastic, uniform):
    categorical = distribution.distribution
    # Exclude the last boundary so roundoff always selects a valid ID.
    boundaries = categorical.probs.double().cumsum(-1)[:, :-1]
    sample = (uniform[:, None] >= boundaries).long().sum(-1)
    value = torch.where(stochastic, sample, distribution.mode())
    log_prob = categorical.logits.gather(-1, value[:, None]).squeeze(-1)
    return value, log_prob


class PolicyGraph(nn.Module):
    """Select and score actions with caller-owned random draws, in dependency order."""

    def __init__(self, actor, inputs):
        super().__init__()
        self.actor = actor
        self.inputs = inputs

    def forward(self, *values):
        features, metadata = self.inputs.bind(values)
        joint = JointActionDistribution(
            self.actor,
            None,
            _encoded=(features, metadata, None),
            exporting=True,
        )
        # Column zero selects stochastic execution. Each field owns a uniform
        # and a standard normal column in the binding's declared action order.
        draws = values[-1]
        stochastic = draws[:, 0] != 0
        decision = ActionDecision()
        batches = []
        score = joint.context.new_zeros((joint.batch,), dtype=torch.float64)
        for name, distribution in joint.field_distributions(decision):
            index = joint.plan.action_names.index(name)
            uniform = draws[:, 1 + 2 * index]
            if isinstance(distribution, RealPredictionDistribution):
                value, latent, component, log_prob = _real_selection(
                    distribution, stochastic, uniform, draws[:, 2 + 2 * index]
                )
                # An unbounded action can be its own latent. ONNX requires a
                # separate named graph result for each public output.
                decision.latents[name] = latent.clone()
                decision.components[name] = component
            else:
                value, log_prob = _categorical_selection(
                    distribution, stochastic, uniform
                )
            active = joint.active_mask(name, decision)
            batches.append(((name,), distribution))
            if active is not None:
                value = torch.where(active, value, joint.plan.fields[name].inactive)
                log_prob = torch.where(active, log_prob, 0.0)
            decision.values[name] = value
            score = score + log_prob
        probabilities = joint.field_probabilities(decision, batches)
        return (
            *(decision.values[name] for name in joint.plan.action_names),
            score.float(),
            *probabilities.values(),
            *(
                decision.latents[name]
                for name in joint.plan.action_names
                if name in decision.latents
            ),
            *(
                decision.components[name]
                for name in joint.plan.action_names
                if name in decision.components
            ),
        )

    @torch.no_grad()
    def validate_outputs(self, inputs, outputs):
        """Compare ORT actions with native selection and replay their conditional scores."""
        history = SequifierInputs(*self.inputs.bind(inputs))
        joint = self.actor.distribution(history, input_encoding="model")
        record, scores, probabilities = unpack_policy_outputs(
            self.actor.config, outputs
        )
        deterministic = inputs[-1][:, 0] == 0
        native = joint.mode()
        for key, expected in native.items():
            _check_output(key, record[key][deterministic], expected[deterministic])

        decision = joint.plan.from_record(record)
        _check_output("joint_log_probability", scores, joint.log_prob(decision))
        for name, expected in joint.categorical_probabilities(decision).items():
            _check_output(name, probabilities[name], expected)


def _check_output(name, actual, expected):
    message = f"ONNX output {name!r} differs from native policy execution"
    if actual.shape != expected.shape:
        raise InputError(
            f"{message}: expected shape {tuple(expected.shape)}, found {tuple(actual.shape)}"
        )
    if expected.is_floating_point():
        rtol, atol = 2e-4, 2e-5
        if not torch.allclose(actual, expected, rtol=rtol, atol=atol):
            maximum = (actual - expected).abs().max().item()
            raise InputError(
                f"{message}: max absolute error {maximum:.6g} ({rtol=}, {atol=})"
            )
    elif not torch.equal(actual, expected):
        count = (actual != expected).sum().item()
        raise InputError(f"{message}: {count} of {expected.numel()} values differ")


def export_policy_graph(config, artifact, name, path):
    actor = load_policy(artifact, interface_name=name)
    inputs, schema = policy_graph_schema(actor.interface, actor.config)
    contract = artifact.model_config.values
    metadata = {
        POLICY_GRAPH_KEY: json.dumps(
            {"interface": name, "version": ContractVersions.POLICY_ONNX}
        ),
        MODEL_CONFIG_KEY: onnx_model_config(contract, name),
    }
    graph = PolicyGraph(actor, inputs)
    OnnxModelExporter().export_graph(
        graph,
        schema,
        path,
        interface_name=name,
        batch_size=config.run.export.prediction.onnx.batch_size,
        training=False,
        validate_outputs=graph.validate_outputs,
        metadata=metadata,
    )
