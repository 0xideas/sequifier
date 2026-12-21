"""Model execution facts, independent of dataset ownership and learning phases."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from sequifier.config.components import BackboneComponentConfig
from sequifier.config.model_interface import (
    ModelSpecModel,
    ResolvedInterfaceStorage,
    ResolvedModelInterface,
)
from sequifier.model.execution_options import ModelExecutionOptions

if TYPE_CHECKING:
    from sequifier.config.train_config import ResolvedSequifierConfig


def component_contract(component, *, include_initialization=True):
    """Keep mappings ordered where their entries determine tensor positions."""

    def child_contract(child):
        return component_contract(child, include_initialization=include_initialization)

    values = dict(component)
    if not include_initialization:
        values.pop("initialization", None)
        values.pop("initialization_seed", None)
    if branches := values.get("branches"):
        values["branches"] = [
            (name, child_contract(branch)) for name, branch in branches.items()
        ]
    if values.get("type") == "horizontal":
        values["groups"] = [
            group if isinstance(group, list) else child_contract(group)
            for group in values["groups"]
        ]
    for name in ("groups", "image_cells"):
        if isinstance(values.get(name), dict):
            values[name] = list(values[name].items())
    return values


def feature_layout_contract(layouts):
    return {
        key: {
            **layout,
            "axes": list(layout["axes"].items()),
            "columns": list(layout["columns"].items()),
        }
        for key, layout in layouts.items()
    }


def interface_architecture_contract(interface):
    """Preserve tensor ordering when comparing serialized interface settings."""
    values = dict(interface)
    for component in ("ingestion", "decoder"):
        values[component] = component_contract(interface[component])
    if layouts := interface.get("feature_layout"):
        values["feature_layout"] = feature_layout_contract(layouts)
    return values


@dataclass
class ModelExecution:
    backbone: BackboneComponentConfig
    interfaces: dict[str, ResolvedModelInterface]
    options: ModelExecutionOptions
    interface_storage: dict[str, ResolvedInterfaceStorage]
    embedding_layer_names: list[str] = field(
        default_factory=lambda: ["backbone.final_norm"]
    )

    def __post_init__(self):
        if not self.interfaces or any(
            name != route.name for name, route in self.interfaces.items()
        ):
            raise ValueError("Model execution requires interfaces keyed by their names")

        if self.interfaces.keys() != self.interface_storage.keys():
            raise ValueError(
                "Each model interface requires fitted preprocessing metadata"
            )

    @property
    def model(self) -> ModelSpecModel:
        """Project the effective architecture for callers that consume a model spec."""
        return ModelSpecModel.model_validate(
            {"backbone": self.backbone, "interfaces": self.interfaces}
        )

    @classmethod
    def from_config(
        cls, config: ResolvedSequifierConfig | ModelExecution
    ) -> ModelExecution:
        return config if isinstance(config, ModelExecution) else config.execution

    @property
    def interface_names(self) -> tuple[str, ...]:
        return tuple(self.interfaces)

    def interface(self, name: str | None = None) -> ResolvedModelInterface:
        if name is None:
            if len(self.interfaces) != 1:
                raise ValueError("A model interface selection is required")
            name = next(iter(self.interfaces))
        return self.interfaces[name]

    def validate(self) -> ModelExecution:
        from sequifier.model.decoders import resolve_decoding_plan
        from sequifier.model.horizontal import horizontal_layout
        from sequifier.model.ingestion_compiler import resolve_ingestion_plan

        for interface in self.interfaces.values():
            if self.backbone.architecture.num_layers == 0 and (
                interface.static_conditioning is not None
                or interface.preconditioning_image_encoder is not None
            ):
                raise ValueError(
                    "Static conditioning prefixes require backbone attention"
                )
            if interface.decoder.type == "joint_targets":
                self.options.validate_transformer_decoder_dtypes()
            interface.validate_backbone_capacity(
                self.options.context_length,
                self.options.training_objective == "bert",
                self.backbone.architecture.max_context_length,
            )
            resolve_ingestion_plan(
                interface,
                self.backbone.architecture,
                causal_attention=self.options.attention == "causal",
            )
            resolve_decoding_plan(interface)
            horizontal_layout(interface, self.interface_storage[interface.name])
        return self
