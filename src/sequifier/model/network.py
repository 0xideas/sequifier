from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import cast

import torch
from torch import Tensor, nn

from sequifier.config.depth_layout import DepthLayoutRegistryModel
from sequifier.diagnostics import InputError, brief
from sequifier.model.backbone import TransformerBackbone
from sequifier.model.decoder_features import DepthReadout
from sequifier.model.decoders import (
    AutoregressiveTransformerDecoderBranch,
    FeatureDecoderBranch,
    TargetDecoderBranch,
    TargetDecoding,
)
from sequifier.model.dtypes import cast_floating_to_module_dtype
from sequifier.model.generation import HISTORY_MEMORY, feedback_value, held_seed_values
from sequifier.model.horizontal import HorizontalLayout, group_state, predict_groups
from sequifier.model.prediction_distribution import PredictionScales
from sequifier.model.tracing import (
    CaptureRequest,
    ForwardContext,
    InterventionBinding,
    TraceContext,
    TraceSite,
    active_trace_context,
    trace_sites,
)
from sequifier.typechecking import beartype, conditional_beartype


@dataclass(frozen=True)
class ModelOutput:
    logits: dict[str, Tensor]
    prediction_positions: slice | Tensor
    auxiliary_logits: dict[str, tuple[Tensor, ...]] = field(default_factory=dict)
    prediction_scales: dict[str, Tensor] = field(default_factory=dict)
    regularization: Tensor | None = None


# Let DDP handle returned tensors that the current objective does not use.
torch.export.register_dataclass(ModelOutput)


@dataclass(frozen=True)
class EncodeRequest:
    interface_name: str | None = None


@dataclass(frozen=True)
class EncodedOutput:
    representation: Tensor


@dataclass(frozen=True)
class DecodeRequest:
    target_columns: tuple[str, ...] | None = None
    positions: slice | Tensor | None = None
    apply_output_transform: bool = False
    apply_final_norm: bool = False


@dataclass(frozen=True)
class GenerationRequest:
    steps: int
    decoder_ids: dict[str, Tensor]


@dataclass(frozen=True)
class TracedModelOutput:
    output: ModelOutput
    captures: dict[str, Tensor] = field(default_factory=dict)


class ModelInterfaceModule(nn.Module):
    """One named ingestion route, optionally with a prediction decoder."""

    @beartype
    def __init__(
        self,
        *,
        ingestion: nn.Module,
        ingestion_adapter: nn.Module,
        decoder: TargetDecoding | None,
        decoder_input_width: int,
        decoding_support: int,
        prediction_length: int,
        target_columns: tuple[str, ...],
        target_column_types: dict[str, str],
        static_condition_encoder: nn.Module | None = None,
        preconditioning_image_encoder: nn.Module | None = None,
        prefix_projection: nn.Module | None = None,
        depth_layouts: DepthLayoutRegistryModel | None = None,
        input_columns: tuple[str, ...] = (),
        input_n_classes: dict[str, int] | None = None,
        generation_inputs: Mapping[str, str] | None = None,
        prediction_links: Mapping[str, str] | None = None,
        image_views: tuple[str, ...] = (),
        horizontal: HorizontalLayout | None = None,
    ) -> None:
        super().__init__()
        if decoding_support <= 0:
            raise ValueError("decoding_support must be positive.")
        self.horizontal = horizontal
        self.group_count = len(horizontal.groups) if horizontal else 1
        self.tail = horizontal.tail if horizontal else 0
        self.ingestion = ingestion
        self.ingestion_adapter = ingestion_adapter
        self.decoder = decoder
        self.prediction_scales: PredictionScales | None = None
        self.depth_layouts = depth_layouts
        self.prediction_links = prediction_links or {}
        behaviors = generation_inputs or {}
        self.held_inputs = tuple(
            name for name, mode in behaviors.items() if mode == "hold_last"
        )
        self.observed_inputs = tuple(
            name for name, mode in behaviors.items() if mode == "observed_history"
        )
        self.feedback_inputs = tuple(
            name
            for name in input_columns
            if behaviors.get(name, "prediction") == "prediction"
        )
        self.image_views = image_views
        self.input_columns = input_columns
        self.input_n_classes = input_n_classes
        self.decoder_input_width = decoder_input_width
        self.decoding_support = decoding_support
        self.prediction_length = prediction_length
        self.target_columns = target_columns
        self.target_column_types = target_column_types
        self.static_condition_encoder = static_condition_encoder
        self.preconditioning_image_encoder = preconditioning_image_encoder
        self.prefix_projection = prefix_projection

    def require_decoder(self) -> TargetDecoding:
        if self.decoder is None:
            raise ValueError("This model interface has no prediction decoder.")
        return self.decoder

    def prediction_scale(self, target: str):
        if self.prediction_scales is None:
            raise ValueError(
                f"{target}: scale: model requires a prediction_distributions entry"
            )
        return self.prediction_scales.scale(target)

    def prefix(self, features: dict[str, Tensor]) -> Tensor | None:
        parts = []
        if self.static_condition_encoder is not None:
            parts.append(self.static_condition_encoder(features).squeeze(1))
        if self.preconditioning_image_encoder is not None:
            parts.append(
                self.preconditioning_image_encoder(features["__preconditioning_image"])
            )
        if not parts:
            return None
        combined = torch.cat(parts, dim=-1)
        if self.prefix_projection is not None:
            combined = self.prefix_projection(
                cast_floating_to_module_dtype(combined, self.prefix_projection)
            )
        return combined.unsqueeze(1)

    @conditional_beartype
    def ingest(
        self, features: dict[str, Tensor], metadata: dict[str, Tensor]
    ) -> Tensor:
        layouts = self.depth_layouts
        if (
            layouts
            and not torch.compiler.is_compiling()
            and not torch.onnx.is_in_onnx_export()
        ):
            from sequifier.config.depth_layout import depth_mask_metadata_key
            from sequifier.io.pt_payload import validate_tensor_inputs

            validate_tensor_inputs(
                {column: features[column] for column in self.input_columns},
                {
                    name: metadata[depth_mask_metadata_key(name)]
                    for name in layouts.root
                },
                layouts,
                n_classes=self.input_n_classes,
                attention_valid_mask=metadata.get("attention_valid_mask"),
            )
        return self.adapt(self.ingestion(features, metadata))

    def adapt(self, hidden):
        return self.ingestion_adapter(
            cast_floating_to_module_dtype(hidden, self.ingestion_adapter)
        )

    def ingest_partition(self, features, metadata, *, observed: bool):
        """Run the existing ingestion on one disjoint group of temporal inputs."""
        if self.horizontal:
            # Exclude complete channels, including positions and projection biases.
            # Merge the disjoint D-wide blocks before applying the shared adapter.
            exclude = tuple(
                name
                for name in self.input_columns + self.image_views
                if (name in self.observed_inputs) != observed
            )
            return self.ingestion(features, metadata, exclude=exclude)
        features = features.copy()
        metadata = metadata.copy()
        for name in self.input_columns:
            if (name in self.observed_inputs) != observed:
                features[name] = torch.zeros_like(features[name])
        for name in self.image_views:
            if (name in self.observed_inputs) != observed:
                metadata[f"__skip_image:{name}"] = metadata["attention_valid_mask"]
        return self.ingest(features, metadata)

    def observed_memory(self, features, metadata):
        tokens = self.ingest_partition(features, metadata, observed=True)
        valid = self.token_mask(metadata["attention_valid_mask"])
        return tokens.masked_fill(~valid[:, :, None], 0.0)

    def token_mask(self, valid):
        return (
            valid.repeat_interleave(self.group_count, dim=1)
            if self.horizontal
            else valid
        )

    @conditional_beartype
    def decoder_input(self, representation: Tensor) -> Tensor:
        if representation.ndim != 3:
            raise ValueError(
                "Representation must have [batch, time, channel] layout, got "
                f"{tuple(representation.shape)}."
            )
        if self.decoding_support == 1:
            return representation
        if (
            not torch.onnx.is_in_onnx_export()
            and self.decoding_support > representation.shape[1]
        ):
            raise ValueError(
                f"decoding_support {self.decoding_support} exceeds sequence length "
                f"{representation.shape[1]}."
            )
        windows = representation.unfold(1, self.decoding_support, 1)
        windows = windows.permute(0, 1, 3, 2).contiguous()
        return windows.reshape(
            representation.shape[0],
            representation.shape[1] - self.decoding_support + 1,
            self.decoding_support * representation.shape[2],
        )

    @conditional_beartype
    def decode(
        self,
        representation: Tensor,
        request: DecodeRequest = DecodeRequest(),
        *,
        teacher_targets: dict[str, Tensor] | None = None,
        teacher_valid_mask: Tensor | None = None,
        trace: TraceContext | None = None,
    ) -> dict[str, Tensor]:
        return self.decode_with_auxiliary(
            representation,
            request,
            teacher_targets=teacher_targets,
            teacher_valid_mask=teacher_valid_mask,
            trace=trace,
        )[0]

    def decode_with_auxiliary(
        self,
        representation: Tensor,
        request: DecodeRequest = DecodeRequest(),
        *,
        teacher_targets: dict[str, Tensor] | None = None,
        teacher_valid_mask: Tensor | None = None,
        trace: TraceContext | None = None,
    ) -> tuple[dict[str, Tensor], dict[str, tuple[Tensor, ...]]]:
        if self.horizontal:
            raise ValueError(
                "Horizontal predictions require the original group history. Call the network with features and metadata."
            )
        decoder_input = self.decoder_input(representation)
        if teacher_targets is not None:
            decoded_length = decoder_input.shape[1]
            teacher_targets = {
                target: values[:, -decoded_length:]
                for target, values in teacher_targets.items()
            }
        if teacher_valid_mask is not None:
            teacher_valid_mask = teacher_valid_mask[:, -decoder_input.shape[1] :]
        if request.positions is not None:
            decoder_input = decoder_input[:, request.positions]
            if teacher_targets is not None:
                teacher_targets = {
                    target: values[:, request.positions]
                    for target, values in teacher_targets.items()
                }
            if teacher_valid_mask is not None:
                teacher_valid_mask = teacher_valid_mask[:, request.positions]
        if trace is not None:
            decoder_input = trace.emit(
                "decoder.input",
                decoder_input,
                axes=("batch", "time", "channel"),
                width=self.decoder_input_width,
            )
        decoded = self.require_decoder()(
            decoder_input,
            teacher_targets=teacher_targets,
            teacher_valid_mask=teacher_valid_mask,
            trace=trace,
            return_auxiliary=True,
        )
        targets = request.target_columns or self.target_columns
        unknown = set(targets).difference(self.target_columns)
        if unknown:
            raise InputError(
                f"Unknown decoder target columns: {brief(sorted(unknown))}."
            )
        outputs = {target: decoded[0][target] for target in targets}
        if request.target_columns is None:
            outputs.update(
                {
                    k: v
                    for k, v in decoded[0].items()
                    if k.startswith("depth_occupancy:")
                }
            )
        auxiliary = {
            target: decoded[1][target] for target in targets if target in decoded[1]
        }
        if request.apply_output_transform:
            outputs = {
                target: (
                    torch.log_softmax(output.float(), dim=-1)
                    if self.target_column_types.get(target) == "categorical"
                    else output
                )
                for target, output in outputs.items()
            }
        return outputs, auxiliary


class ComposableTransformerNetwork(nn.Module):
    """A shared backbone with explicitly selected named model interfaces."""

    @beartype
    def __init__(
        self,
        *,
        backbone: TransformerBackbone,
        interfaces: dict[str, ModelInterfaceModule],
        attention_mask_policy: Tensor,
        attention_mask_policy_with_prefix: Tensor,
        context_length: int,
    ) -> None:
        super().__init__()
        if not interfaces:
            raise ValueError("At least one model interface is required.")
        self.backbone = backbone
        self.interfaces = nn.ModuleDict(interfaces)
        self._context_length = context_length
        self.register_buffer(
            "attention_mask_policy", attention_mask_policy, persistent=False
        )
        self.register_buffer(
            "attention_mask_policy_with_prefix",
            attention_mask_policy_with_prefix,
            persistent=False,
        )

    @property
    @conditional_beartype
    def model_dim(self) -> int:
        return int(self.backbone.model_dim)

    @property
    @conditional_beartype
    def context_length(self) -> int:
        return self._context_length

    @conditional_beartype
    def resolve_interface(self, interface_name: str | None) -> ModelInterfaceModule:
        if interface_name is None:
            if len(self.interfaces) != 1:
                raise ValueError(
                    "interface_name is required when the model has multiple interfaces"
                )
            interface_name = next(iter(self.interfaces))
        if interface_name not in self.interfaces:
            raise ValueError(f"Unknown model interface {interface_name!r}.")
        return self.interfaces[interface_name]

    @conditional_beartype
    def regularization_loss(self, interface_name: str | None = None) -> Tensor:
        """Return decoder regularization through an explicit model contract."""

        route = self.resolve_interface(interface_name)
        if route.decoder is not None:
            return route.decoder.regularization_loss()
        parameter = next(route.parameters(), None)
        device = parameter.device if parameter is not None else torch.device("cpu")
        return torch.zeros((), device=device)

    def structural_metadata(self) -> dict[str, object]:
        return {
            "state_dict_prefixes": ("backbone.", "interfaces."),
            "interfaces": tuple(self.interfaces),
            "context_length": self.context_length,
            "model_dim": self.model_dim,
        }

    @conditional_beartype
    def trace_catalog_for(
        self, interface_name: str | None = None
    ) -> tuple[TraceSite, ...]:
        route = self.resolve_interface(interface_name)
        decoder = route.require_decoder()
        branch_counts = {
            name: tuple(
                cast(
                    TargetDecoderBranch | AutoregressiveTransformerDecoderBranch, branch
                ).hidden_dims
            )
            for name, branch in decoder.branches.items()
        }
        architecture = self.backbone.architecture
        sites = list(
            trace_sites(
                num_layers=len(self.backbone.layers),
                model_width=self.model_dim,
                attention_width=self.model_dim // architecture.attention.num_heads,
                decoder_input_width=route.decoder_input_width,
                decoder_branches=branch_counts,
                target_branches=dict(decoder.target_to_branch),
                depth_targets=tuple(
                    target
                    for branch in decoder.branches.values()
                    if isinstance(branch, FeatureDecoderBranch)
                    and isinstance(branch.readout, DepthReadout)
                    for target in branch.target_columns
                ),
            )
        )
        for branch_name, branch in decoder.branches.items():
            if isinstance(branch, AutoregressiveTransformerDecoderBranch):
                sites.extend(branch.trace_sites(branch_name))
        if route.horizontal:
            base_sites = tuple(sites)
            for index, targets in enumerate(route.horizontal.target_groups):
                if not targets:
                    continue
                prefixes = tuple(
                    f"decoder.branch.{decoder.target_to_branch[name]}."
                    for name in targets
                )
                for site in base_sites:
                    if site.name.startswith(prefixes):
                        if (
                            ".logits." in site.name
                            and site.name.split(".logits.")[-1] not in targets
                        ):
                            continue
                    elif site.name != "decoder.input" and (
                        route.horizontal.bert or not site.name.startswith("backbone.")
                    ):
                        continue
                    sites.append(
                        TraceSite(f"group.{index}.{site.name}", site.axes, site.width)
                    )
        return tuple(sites)

    @property
    @conditional_beartype
    def trace_catalog(self) -> tuple[TraceSite, ...]:
        catalogs = [self.trace_catalog_for(name) for name in self.interfaces]
        by_name: dict[str, TraceSite] = {}
        for catalog in catalogs:
            for site in catalog:
                previous = by_name.get(site.name)
                if previous is not None and previous != site:
                    raise ValueError(
                        f"Trace site {site.name!r} has incompatible interface shapes."
                    )
                by_name[site.name] = site
        return tuple(by_name.values())

    @conditional_beartype
    def _build_attention_mask(
        self,
        valid_mask: Tensor,
        dtype: torch.dtype,
        prefix: bool = False,
        *,
        length: int | None = None,
    ) -> Tensor:
        batch_size, context_length = valid_mask.shape
        expected = length or self.context_length
        if not torch.onnx.is_in_onnx_export() and context_length != expected:
            raise ValueError(
                f"valid_mask sequence length ({context_length}) must match "
                f"model sequence length ({expected})."
            )
        if prefix:
            valid_mask = torch.cat(
                (torch.ones_like(valid_mask[:, :1]), valid_mask), dim=1
            )
        total_length = context_length + int(prefix)
        policy = (
            self.attention_mask_policy_with_prefix
            if prefix
            else self.attention_mask_policy
        )
        base_mask = (
            policy[:total_length, :total_length]
            .to(device=valid_mask.device, dtype=dtype)
            .view(1, 1, total_length, total_length)
        )
        padding_mask = torch.zeros(
            batch_size,
            1,
            1,
            total_length,
            device=valid_mask.device,
            dtype=dtype,
        )
        return base_mask + padding_mask.masked_fill(
            (~valid_mask.bool())[:, None, None, :], float("-inf")
        )

    def _history_inputs(self, route, features, metadata, trace):
        valid_mask = route.token_mask(metadata["attention_valid_mask"].bool())
        if route.observed_inputs:
            memory = metadata.get(HISTORY_MEMORY)
            if memory is None:
                memory = route.observed_memory(features, metadata)
            rolling = route.ingest_partition(features, metadata, observed=False)
            hidden = rolling + memory.to(rolling.dtype)
            if route.horizontal:
                hidden = route.adapt(hidden)
        else:
            hidden = route.ingest(features, metadata)
        if hidden.ndim != 3:
            raise ValueError(
                "Ingestion must produce [batch, time, channel], got "
                f"{tuple(hidden.shape)}."
            )
        if not torch.onnx.is_in_onnx_export() and valid_mask.shape != hidden.shape[:2]:
            raise ValueError(
                f"Invalid attention_valid_mask shape {tuple(valid_mask.shape)} "
                f"for ingestion output {tuple(hidden.shape)}."
            )
        if route.tail:
            hidden = torch.nn.functional.pad(hidden, (0, 0, 0, route.tail))
            valid_mask = torch.nn.functional.pad(valid_mask, (0, route.tail))
        if trace is not None:
            hidden = trace.emit(
                "ingestion.output",
                hidden,
                axes=("batch", "time", "channel"),
                width=self.backbone.input_dim,
            )
        return hidden, valid_mask, route.prefix(features)

    def _attention(self, route, hidden, valid_mask, prefix):
        return self._build_attention_mask(
            valid_mask,
            hidden.dtype,
            prefix=prefix is not None,
            length=self.context_length * route.group_count + route.tail,
        )

    @conditional_beartype
    def backbone_inputs(
        self,
        features: dict[str, Tensor],
        metadata: dict[str, Tensor],
        *,
        interface_name: str | None = None,
        trace: TraceContext | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor | None]:
        route = self.resolve_interface(interface_name)
        hidden, valid_mask, prefix = self._history_inputs(
            route, features, metadata, trace
        )
        hidden = hidden.masked_fill(~valid_mask[:, :, None], 0.0)
        return (
            hidden,
            self._attention(route, hidden, valid_mask, prefix),
            valid_mask,
            prefix,
        )

    def _encode_tokens(self, route, hidden, valid, prefix, trace):
        attention = (
            self._attention(route, hidden, valid, prefix)
            if len(self.backbone.layers)
            else None
        )
        hidden = self.backbone(
            hidden.masked_fill(~valid[:, :, None], 0.0),
            attention,
            trace=trace,
            prefix=prefix,
        )
        if prefix is not None:
            hidden = hidden[:, 1:]
        return hidden.masked_fill(~valid[:, :, None], 0.0)

    @conditional_beartype
    def encode(
        self,
        features: dict[str, Tensor],
        metadata: dict[str, Tensor],
        *,
        interface_name: str | None = None,
        trace: TraceContext | None = None,
        preserve_groups: bool = False,
    ) -> Tensor:
        route = self.resolve_interface(interface_name)
        hidden, valid, prefix = self._history_inputs(route, features, metadata, trace)
        hidden = self._encode_tokens(route, hidden, valid, prefix, trace)
        if route.horizontal:
            if preserve_groups:
                # Exclude the placeholder tokens for the next action prefix.
                return hidden[:, : hidden.size(1) - route.tail]
            return hidden[:, route.group_count - 1 :: route.group_count]
        return hidden

    @conditional_beartype
    def decode_representation(
        self,
        representation: Tensor,
        request: DecodeRequest = DecodeRequest(),
        *,
        teacher_targets: dict[str, Tensor] | None = None,
        teacher_valid_mask: Tensor | None = None,
        interface_name: str | None = None,
        trace: TraceContext | None = None,
    ) -> dict[str, Tensor]:
        route = self.resolve_interface(interface_name)
        if (
            not torch.onnx.is_in_onnx_export()
            and representation.shape[-1] != self.model_dim
        ):
            raise ValueError(
                f"Representation width must be {self.model_dim}, got "
                f"{representation.shape[-1]}."
            )
        if request.apply_final_norm:
            representation = self.backbone.final_norm(
                cast_floating_to_module_dtype(representation, self.backbone.final_norm)
            )
        return route.decode(
            representation,
            request,
            teacher_targets=teacher_targets,
            teacher_valid_mask=teacher_valid_mask,
            trace=trace,
        )

    def group_contexts(self, features, metadata, *, interface_name, rows, steps):
        """Start independent policy decisions from complete, unlabelled histories."""
        state = group_state(self, features, metadata, interface_name, rows, steps)
        return state, state.context(self, 0)

    def advance_group(self, state, group_index, values):
        state = state.append(group_index, values)
        return state, state.context(self, group_index + 1)

    def _generate(
        self,
        route: ModelInterfaceModule,
        features: dict[str, Tensor],
        metadata: dict[str, Tensor],
        generation: GenerationRequest,
        interface_name: str | None,
        trace: TraceContext | None,
    ) -> tuple[dict[str, Tensor], dict[str, tuple[Tensor, ...]]]:
        """Decode the right edge and feed it into the next context, retaining gradients."""
        request = DecodeRequest(positions=slice(-1, None))
        if route.observed_inputs:
            metadata = {
                **metadata,
                HISTORY_MEMORY: route.observed_memory(features, metadata),
            }
        held, held_masks = held_seed_values(route.held_inputs, features, metadata)
        outputs = []
        auxiliary = []
        for step in range(generation.steps):
            if route.horizontal:
                logits, components = predict_groups(
                    self, features, metadata, interface_name, count=1, trace=trace
                )
            else:
                hidden = self.encode(
                    features, metadata, interface_name=interface_name, trace=trace
                )
                logits, components = route.decode_with_auxiliary(
                    hidden, request, trace=trace
                )
            outputs.append(logits)
            auxiliary.append(components)
            if step + 1 == generation.steps:
                break

            features = features.copy()
            next_values = held.copy()
            for name in route.feedback_inputs:
                value = logits[name]
                generated = (
                    generation.decoder_ids[name][value.argmax(dim=-1)]
                    if name in generation.decoder_ids
                    else feedback_value(
                        value.squeeze(-1), route.prediction_links.get(name)
                    )
                )
                next_values[name] = generated
            for name, generated in next_values.items():
                history = features[name]
                features[name] = torch.cat(
                    (history[:, 1:], generated.to(history.dtype)), dim=1
                )
            metadata = metadata.copy()
            for name, value in held_masks.items():
                metadata[name] = torch.cat((metadata[name][:, 1:], value), dim=1)
            mask = metadata["attention_valid_mask"]
            metadata["attention_valid_mask"] = torch.cat(
                (mask[:, 1:], torch.ones_like(mask[:, -1:])), dim=1
            )

        return (
            {
                name: torch.cat([step[name] for step in outputs], dim=1)
                for name in outputs[0]
            },
            {
                name: tuple(
                    torch.cat(parts, dim=1)
                    for parts in zip(*(step[name] for step in auxiliary))
                )
                for name in auxiliary[0]
            },
        )

    @conditional_beartype
    def forward(
        self,
        features: dict[str, Tensor],
        metadata: dict[str, Tensor],
        *,
        teacher_targets: dict[str, Tensor] | None = None,
        teacher_valid_mask: Tensor | None = None,
        interface_name: str | None = None,
        trace: TraceContext | None = None,
        include_regularization: bool = False,
        generation: GenerationRequest | None = None,
        prediction_only: bool = False,
        independent_targets: bool = False,
    ) -> ModelOutput:
        if trace is None:
            trace = active_trace_context()
        if trace is not None and not trace.forward_context.metadata:
            trace.forward_context.metadata.update(metadata)
        route = self.resolve_interface(interface_name)
        if route.horizontal and generation is None:
            count = (
                route.prediction_length
                if prediction_only
                else self.context_length - route.decoding_support + 1
            )
            logits, auxiliary_logits = predict_groups(
                self,
                features,
                metadata,
                interface_name,
                count=count,
                teacher_targets=teacher_targets,
                teacher_valid_mask=teacher_valid_mask,
                independent_targets=independent_targets,
                trace=trace,
            )
            positions = slice(-route.prediction_length, None)
        elif generation is None:
            representation = self.encode(
                features, metadata, interface_name=interface_name, trace=trace
            )
            logits, auxiliary_logits = route.decode_with_auxiliary(
                representation,
                teacher_targets=teacher_targets,
                teacher_valid_mask=teacher_valid_mask,
                trace=trace,
            )
            positions = slice(-route.prediction_length, None)
        else:
            logits, auxiliary_logits = self._generate(
                route, features, metadata, generation, interface_name, trace
            )
            positions = slice(None)
        return ModelOutput(
            logits=logits,
            prediction_positions=positions,
            auxiliary_logits=auxiliary_logits,
            regularization=self.regularization_loss(interface_name)
            if include_regularization
            else None,
            prediction_scales={
                target: route.prediction_scale(target)
                for target in route.prediction_scales.log_scales
            }
            if route.prediction_scales is not None
            else {},
        )

    @conditional_beartype
    def trace(
        self,
        features: dict[str, Tensor],
        metadata: dict[str, Tensor],
        request: CaptureRequest,
        *,
        interface_name: str | None = None,
        interventions: tuple[InterventionBinding, ...] = (),
    ) -> TracedModelOutput:
        available = {site.name for site in self.trace_catalog_for(interface_name)}
        requested = set(request.sites).union(binding.site for binding in interventions)
        unknown = requested.difference(available)
        if unknown:
            raise InputError(f"Unknown trace sites: {brief(sorted(unknown))}.")
        context = TraceContext(
            request,
            interventions=interventions,
            forward_context=ForwardContext(training=self.training, metadata=metadata),
        )
        output = self(features, metadata, interface_name=interface_name, trace=context)
        return TracedModelOutput(output=output, captures=dict(context.captures))
