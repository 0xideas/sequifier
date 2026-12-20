"""Own reference resolution, validation and frozen weight reuse."""

import hashlib
from copy import deepcopy
from pathlib import Path

import torch

from sequifier.artifacts.model_artifact import read_execution_artifact
from sequifier.artifacts.model_config import validate_execution_attachment
from sequifier.planning.artifacts import ProjectFiles
from sequifier.rl.checkpoint import load_policy
from sequifier.rl.run_state import require_equal


def _dpo_reference_key(weights):
    """Compare the frozen CPU snapshots independently of their provenance."""
    digest = hashlib.sha256()
    for name, value in sorted(weights.items()):
        digest.update(repr((name, value.dtype, tuple(value.shape))).encode())
        flat = value.detach().cpu().contiguous().view(-1)
        digest.update(flat.view(torch.uint8).numpy())
    return {"weights": digest.hexdigest()}


class PolicyReferences:
    def __init__(self, config, recovery, *, resuming):
        self.config, self.recovery = config, recovery
        self.artifacts = {}
        self.project = ProjectFiles(config.project_root)
        if resuming and config.initialize_from:
            require_equal(
                recovery.initialization["path"],
                config.initialize_from,
                "resume.initialize_from",
            )
        for index, phase in enumerate(config.phases):
            reference = phase.reference_config
            if reference is None or reference.source != "artifact":
                continue
            if Path(reference.path).is_file():
                _, identity = self._artifact(reference.path)
                expected = recovery.reference_contract.setdefault(
                    str(config.phase_offset + index), identity
                )
                require_equal(
                    expected, identity, f"phases.{phase.name}.reference.weights"
                )
            elif index > recovery.phase_index or (
                index == recovery.phase_index and recovery.phase_state is None
            ):
                raise FileNotFoundError(
                    f"reference artifact required before phase start: {reference.path}"
                )
        # Completed references and initialization are no longer needed in memory.
        pending = {
            reference.path
            for phase in config.phases[recovery.phase_index :]
            if (reference := phase.reference_config) is not None
            and reference.source == "artifact"
        }
        self.artifacts = {
            path: value for path, value in self.artifacts.items() if path in pending
        }

    def _artifact(self, path):
        if path not in self.artifacts:
            artifact = read_execution_artifact(path)
            # Validate target groups before load_policy replaces the saved aliases.
            validate_execution_attachment(
                artifact.model_config.values, self.config.parent.execution
            )
            source = load_policy(
                artifact,
                device="cpu",
                interface_name=self.config.policy.interface_name,
                binding=self.config.policy,
                model=self.config.parent.execution.model,
            )
            self.recovery.representation.validate_actor(source, f"reference.{path}")
            weights = source.network.state_dict()
            self.artifacts[path] = (
                weights,
                {
                    "artifact": self.project.name(path),
                    "interface": self.config.policy.interface_name,
                },
            )
        return self.artifacts[path]

    def resolve(self, actor, index, incoming_binding):
        recovery = self.recovery
        phase = self.config.phases[recovery.phase_index]
        declaration = phase.reference_config
        if declaration is None:
            return None, None, None
        if declaration.source == "phase_start":
            weights, identity = recovery.incoming_actor, incoming_binding
        elif recovery.phase_state is not None:
            weights = recovery.phase_state["reference"]
            identity = recovery.reference_contract[str(index)]
        else:
            weights, identity = self._artifact(declaration.path)
            require_equal(
                recovery.reference_contract[str(index)],
                identity,
                "reference.artifact.weights",
            )
        reference = deepcopy(actor).eval().requires_grad_(False)
        reference.network.load_state_dict(weights, strict=True)
        evaluation_key = (
            _dpo_reference_key(weights)
            if phase.algorithm == "dpo" and phase.evaluation is not None
            else None
        )
        return reference, identity, evaluation_key


def validate_reference_state(phase, recovery, index):
    weights = recovery.phase_state["reference"]
    reference = phase.reference_config
    embedded = reference is not None and reference.source == "artifact"
    if embedded != (weights is not None):
        raise ValueError("checkpoint reference disagrees with the phase")
    if embedded:
        from sequifier.rl.run_checkpoint import validate_finite_state

        validate_finite_state(weights, "reference")
        if str(index) not in recovery.reference_contract:
            raise ValueError("Missing reference binding")
