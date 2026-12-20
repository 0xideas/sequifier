from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, cast

import torch
from torch import nn

from sequifier.artifacts.state_dict import canonical_parameter_name
from sequifier.config.initialization_config import ModelInitializationConfig
from sequifier.diagnostics import InputError, brief
from sequifier.helpers import get_torch_dtype
from sequifier.model.backbone import TransformerBackbone
from sequifier.model.decoders import build_target_decoding
from sequifier.model.execution import ModelExecution
from sequifier.model.horizontal import horizontal_layout
from sequifier.model.images import LoRAConv2d
from sequifier.model.ingestion_compiler import compile_feature_ingestion
from sequifier.model.ingestions import BaseFeatureIngestion, IngestionOutputProjection
from sequifier.model.initialization import (
    initialize_model_weights,
    initialize_owned_ingestion,
)
from sequifier.model.initialization_seed import derived_seed, isolated_initialization
from sequifier.model.layers import SequifierEncoderLayer
from sequifier.model.network import ComposableTransformerNetwork, ModelInterfaceModule
from sequifier.model.parameter_catalog import parameter_component
from sequifier.model.parameter_groups import (
    CONVOLUTIONS,
    NORMALIZATIONS,
    ParameterAssignments,
)
from sequifier.model.static_conditioning import StaticConditionEncoder
from sequifier.objectives import BERTObjective, CausalObjective
from sequifier.typechecking import beartype


def validate_hash_contracts(network: ComposableTransformerNetwork, config: Any) -> None:
    """Check persisted codec buffers after weights are restored."""
    from sequifier.model.ingestions import EmbeddingFeatureIngestion, MultiHashEmbedding

    for name, interface in ModelExecution.from_config(config).interfaces.items():
        route = network.resolve_interface(name)
        for column, expected in interface.categorical_hash_contracts.items():
            from sequifier.model.hash_codec import CategoricalHashCodec

            fresh = CategoricalHashCodec(
                interface.categorical_hashing[column],
                interface.n_classes[column],
                interface.target_decoder_ids.get(column),
            )
            if fresh.contract() != expected:
                raise ValueError(
                    f"Resolved hash contract for {column!r} differs from its configuration"
                )
            if column in interface.target_decoder_ids:
                codec = route.require_decoder().hash_codec(column)
                if codec.contract() != expected:
                    raise ValueError(
                        f"Persisted hash codec for {column!r} differs from its resolved contract"
                    )
            if column in interface.input_columns and expected["type"] == "multi_hash":
                for module in route.ingestion.modules():
                    if (
                        isinstance(module, EmbeddingFeatureIngestion)
                        and column in module.encoder
                    ):
                        embedding = module.encoder[column]
                        if isinstance(embedding, MultiHashEmbedding) and (
                            embedding.multipliers.tolist() != expected["multipliers"]
                            or embedding.offsets.tolist() != expected["offsets"]
                        ):
                            raise ValueError(
                                f"Persisted input hash coefficients for {column!r} differ from its resolved contract"
                            )


@beartype
def compile_unique_layers(layers: nn.ModuleList) -> None:
    """Compile distinct layers in place to preserve aliases and checkpoint keys."""
    for layer in layers.children():
        layer.compile()


@beartype
def _apply_layer_dtypes(network: nn.Module, config: Any) -> None:
    layer_config = config.options.layer_type_dtypes
    if not layer_config:
        return
    owners: dict[torch.Tensor, set[nn.Module]] = {}
    requests = []
    for name, module in network.named_modules(remove_duplicate=False):
        if isinstance(module, nn.Linear) and (
            parameter_component(canonical_parameter_name(name)) == "decoder"
        ):
            keys = ("decoder", "linear")
        elif isinstance(module, (nn.Linear, nn.MultiheadAttention)):
            keys = ("linear",)
        elif isinstance(module, nn.Embedding):
            keys = ("embedding",)
        elif isinstance(module, (*CONVOLUTIONS, LoRAConv2d)):
            keys = ("conv", "linear", "embedding")
        elif isinstance(module, NORMALIZATIONS):
            keys = ("norm",)
        else:
            continue
        # Match the recursive scope of Module.to(), including attention.out_proj.
        for parameter in module.parameters():
            owners.setdefault(parameter, set()).add(module)
        if key := next((k for k in keys if k in layer_config), None):
            requests.append((module, key))

    # A tied projection needs one dtype for its weight and bias. Follow ties
    # through their owners before casting, even when only one alias has a rule.
    assignments = ParameterAssignments[str](network, "layer_type_dtypes")
    resolved = {}
    while requests:
        module, key = requests.pop()
        dtype = layer_config[key]
        assignments.assign(module.parameters(), key, dtype)
        if module in resolved:
            continue
        resolved[module] = dtype
        for parameter in module.parameters():
            for owner in owners.pop(parameter, ()):
                if owner not in resolved:
                    requests.append((owner, key))
    for module, dtype in resolved.items():
        module.to(dtype=get_torch_dtype(dtype))


@dataclass(frozen=True)
class _ComponentInitialization:
    module: nn.Module
    policy: ModelInitializationConfig
    seed: int | None = None


@beartype
def _initialize_components(
    components: dict[str, _ComponentInitialization], logger: Any
) -> None:
    configured_targets: set[tuple[str, str]] = set()
    matched_targets: set[tuple[str, str]] = set()
    for component in components.values():
        module, initialization = component.module, component.policy
        configured_targets.update(initialization.configured_targets())
        with isolated_initialization(component.seed):
            if (
                isinstance(module, BaseFeatureIngestion)
                and module.initialization_config is not None
            ):
                matched = initialize_owned_ingestion(
                    module, initialization, warn_unmatched=False
                )
            else:
                matched = initialize_model_weights(
                    module, initialization, warn_unmatched=False
                )
        matched_targets.update(matched)
    unmatched = configured_targets.difference(matched_targets)
    if unmatched:
        targets = ", ".join(f"{group}.{kind}" for group, kind in sorted(unmatched))
        logger.warning(f"Initialization overrides matched no parameters: {targets}")


@beartype
def _build_composable_network(
    config: ModelExecution,
    *,
    device: torch.device,
    initialize: bool,
    restored_history_interface: str | None,
    logger: Any,
    encoder_interface: str | None = None,
) -> ComposableTransformerNetwork:
    interfaces = (
        config.interfaces
        if encoder_interface is None
        else {encoder_interface: config.interface(encoder_interface)}
    )
    backbone_seed = config.backbone.initialization_seed
    with isolated_initialization(derived_seed(backbone_seed, (), "constructor")):
        backbone = TransformerBackbone(config.backbone.architecture)
    backbone_initialization = _ComponentInitialization(
        backbone,
        config.backbone.initialization,
        derived_seed(backbone_seed, (), "initializer"),
    )

    routes = {}
    route_initialization_components: dict[str, _ComponentInitialization] = {}
    for name, interface in interfaces.items():
        load_pretrained = (
            initialize and device.type != "meta" and name != restored_history_interface
        )
        built_ingestion = compile_feature_ingestion(
            hparams=interface,
            architecture=config.backbone.architecture,
            causal_attention=config.options.attention == "causal",
            direct_real_dtype_provider=lambda: (
                cast(
                    SequifierEncoderLayer, backbone.layers[0]
                ).ff.get_first_layer_dtype()
                if len(backbone.layers)
                else torch.float32
            ),
            max_concat_tensors=config.options.max_concat_tensors,
            load_pretrained=load_pretrained,
        )
        from sequifier.model.ingestions import EmbeddingFeatureIngestion

        applied_hash_columns = {
            column
            for module in built_ingestion.module.modules()
            if isinstance(module, EmbeddingFeatureIngestion)
            for column in module.hashing
        }
        missing_hash_inputs = (
            set(interface.categorical_hashing) & set(interface.input_columns)
        ) - applied_hash_columns
        if missing_hash_inputs:
            raise InputError(
                "categorical_hashing input columns require an embedding ingestion "
                f"branch: {brief(sorted(missing_hash_inputs))}"
            )
        ingestion_seed = interface.ingestion.initialization_seed
        with isolated_initialization(
            derived_seed(ingestion_seed, ("adapter",), "constructor")
        ):
            adapter: nn.Module = (
                nn.Identity()
                if built_ingestion.width == backbone.input_dim
                else IngestionOutputProjection(
                    built_ingestion.width, backbone.input_dim
                )
            )
        decoder = None
        if encoder_interface is None:
            decoder = build_target_decoding(interface, model_dim=backbone.model_dim)
            for column, expected in interface.categorical_hash_contracts.items():
                actual = (
                    decoder.hash_codecs[column].contract()
                    if column in decoder.hash_codecs
                    else None
                )
                if column in interface.target_decoder_ids and actual != expected:
                    raise ValueError(
                        f"Persisted categorical hash contract for {column!r} differs "
                        "from the resolved decoder codec."
                    )
        static_encoder = None
        if interface.static_conditioning is not None:
            with isolated_initialization(
                derived_seed(ingestion_seed, ("static_conditioning",), "constructor")
            ):
                static_encoder = StaticConditionEncoder(
                    interface.static_conditioning.columns,
                    interface.static_categorical_columns,
                    interface.static_real_columns,
                    interface.n_classes,
                    backbone.model_dim,
                    interface.static_conditioning.total_embedding_dim,
                    interface.static_conditioning.feature_embedding_dims,
                )
        image_prefix_encoder = None
        if interface.preconditioning_image_encoder is not None:
            from sequifier.model.images import ImagePrefixEncoder

            image_source = interface.preconditioning_image
            if image_source is None:
                raise ValueError(
                    "Metadata lacks the configured preconditioning image source"
                )
            with isolated_initialization(
                derived_seed(
                    ingestion_seed, ("preconditioning_image_encoder",), "constructor"
                )
            ):
                image_prefix_encoder = ImagePrefixEncoder(
                    interface.preconditioning_image_encoder,
                    backbone.model_dim,
                    len(image_source.views),
                    load_pretrained,
                )
        prefix_projection = None
        if static_encoder is not None and image_prefix_encoder is not None:
            with isolated_initialization(
                derived_seed(ingestion_seed, ("prefix_projection",), "constructor")
            ):
                prefix_projection = nn.Linear(
                    2 * backbone.model_dim, backbone.model_dim
                )
        routes[name] = ModelInterfaceModule(
            horizontal=horizontal_layout(interface, config.interface_storage[name]),
            ingestion=built_ingestion.module,
            ingestion_adapter=adapter,
            decoder=decoder,
            decoder_input_width=interface.decoder_support_tokens * backbone.model_dim,
            decoding_support=interface.decoder.support_length,
            prediction_length=interface.decoder.prediction_length,
            target_columns=tuple(interface.target_columns),
            target_column_types=dict(interface.target_column_types),
            static_condition_encoder=static_encoder,
            preconditioning_image_encoder=image_prefix_encoder,
            prefix_projection=prefix_projection,
            depth_layouts=interface.depth_layouts.relevant_layouts(
                interface.input_columns
            ),
            input_columns=tuple(interface.input_columns),
            generation_inputs=interface.generation_inputs,
            prediction_links=interface.prediction_links,
            image_views=tuple(sorted(interface.feature_selection.images)),
            input_n_classes=interface.n_classes,
        )
        from sequifier.model.prediction_distribution import PredictionScales

        distributions = interface.prediction_distributions
        if encoder_interface is None and distributions:
            routes[name].prediction_scales = PredictionScales(distributions).to(device)
        route_initialization_components.update(
            {
                f"interfaces.{name}.ingestion": _ComponentInitialization(
                    built_ingestion.module,
                    interface.ingestion.initialization,
                    built_ingestion.module.initialization_seed,
                ),
                f"interfaces.{name}.ingestion_adapter": _ComponentInitialization(
                    adapter,
                    interface.ingestion.initialization,
                    derived_seed(ingestion_seed, ("adapter",), "initializer"),
                ),
            }
        )
        if decoder is not None:
            route_initialization_components[f"interfaces.{name}.decoder"] = (
                _ComponentInitialization(
                    decoder,
                    interface.decoder.initialization,
                )
            )
        if static_encoder is not None:
            route_initialization_components[
                f"interfaces.{name}.static_condition_encoder"
            ] = _ComponentInitialization(
                static_encoder,
                interface.ingestion.initialization,
                derived_seed(ingestion_seed, ("static_conditioning",), "initializer"),
            )
        for component, module in (
            ("preconditioning_image_encoder", image_prefix_encoder),
            ("prefix_projection", prefix_projection),
        ):
            if module is not None:
                route_initialization_components[f"interfaces.{name}.{component}"] = (
                    _ComponentInitialization(
                        module,
                        interface.ingestion.initialization,
                        derived_seed(ingestion_seed, (component,), "initializer"),
                    )
                )

    attention_objective = (
        CausalObjective if config.options.attention == "causal" else BERTObjective
    )
    length = max(
        config.options.context_length * route.group_count + route.tail
        for route in routes.values()
    )
    network = ComposableTransformerNetwork(
        backbone=backbone,
        interfaces=routes,
        attention_mask_policy=attention_objective.build_attention_mask_policy(length),
        attention_mask_policy_with_prefix=attention_objective.build_attention_mask_policy(
            length + 1
        ),
        context_length=config.options.context_length,
    )
    if initialize:
        if len(config.interfaces) == 1:
            # Single-interface initializers consume random draws in execution order.
            name = next(iter(routes))
            initialization_components = {
                f"interfaces.{name}.ingestion": route_initialization_components[
                    f"interfaces.{name}.ingestion"
                ],
                f"interfaces.{name}.ingestion_adapter": (
                    route_initialization_components[
                        f"interfaces.{name}.ingestion_adapter"
                    ]
                ),
                "backbone": backbone_initialization,
            }
            for component in (
                "decoder",
                "static_condition_encoder",
                "preconditioning_image_encoder",
                "prefix_projection",
            ):
                key = f"interfaces.{name}.{component}"
                if key in route_initialization_components:
                    initialization_components[key] = route_initialization_components[
                        key
                    ]
        else:
            initialization_components = {
                "backbone": backbone_initialization,
                **route_initialization_components,
            }
        _initialize_components(initialization_components, logger)
    _apply_layer_dtypes(network, config)
    network.to(device)
    return network


@beartype
def build_transformer_network(
    config: Any,
    *,
    device: torch.device,
    initialize: bool = True,
    restored_history_interface: str | None = None,
    logger: Any | None = None,
) -> ComposableTransformerNetwork:
    """Build one shared backbone and every distinct named model interface."""

    resolved_logger: Any = logger if logger is not None else logging.getLogger(__name__)
    return _build_composable_network(
        ModelExecution.from_config(config),
        device=device,
        initialize=initialize,
        restored_history_interface=restored_history_interface,
        logger=resolved_logger,
    )


def build_history_encoder(
    config: Any,
    interface_name: str,
    *,
    device: torch.device,
    restored_history: bool,
) -> ComposableTransformerNetwork:
    """Build the selected ingestion path and backbone, using the actor's namespaces."""
    return _build_composable_network(
        ModelExecution.from_config(config),
        device=device,
        initialize=True,
        restored_history_interface=interface_name if restored_history else None,
        logger=logging.getLogger(__name__),
        encoder_interface=interface_name,
    )
