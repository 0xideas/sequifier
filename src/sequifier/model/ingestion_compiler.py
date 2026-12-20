from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Optional

import torch
from loguru import logger

from sequifier.config.components import (
    BackboneArchitectureConfig,
    EmbeddingIngestionConfig,
)
from sequifier.config.image_config import image_views, ingestion_leaves
from sequifier.config.model_interface import ResolvedModelInterface
from sequifier.diagnostics import InputError, brief, field_diff
from sequifier.model.ingestions import (
    STRUCTURED_BLOCK_HANDLERS,
    AxisShape,
    BaseFeatureIngestion,
    CompositeFeatureIngestion,
    EmbeddingFeatureIngestion,
    FeaturePoolFeatureIngestion,
    GroupedFeatureIngestion,
    HorizontalFeatureIngestion,
    PassthroughFeatureIngestion,
    SiameseFeatureIngestion,
    StructuredFeatureIngestion,
    TemporalConvFeatureIngestion,
    _feature_dims_for_columns,
    _split_columns,
)
from sequifier.model.initialization_seed import derived_seed, isolated_initialization
from sequifier.objectives import get_objective_class
from sequifier.typechecking import beartype


@dataclass(frozen=True)
class ResolvedIngestionBranch:
    """Validated branch configuration together with its tensor contract."""

    name: Optional[str]
    config: Any
    columns: tuple[str, ...]
    categorical_columns: tuple[str, ...]
    real_columns: tuple[str, ...]
    width: int
    usage: str
    layout: Optional[Any] = None
    children: tuple["ResolvedIngestionBranch", ...] = ()

    @property
    def inputs(self) -> tuple[str, ...]:
        return self.columns + tuple(sorted(image_views(self.config)))


@dataclass(frozen=True)
class BuiltIngestion:
    """An ingestion module and the width it produces."""

    module: BaseFeatureIngestion
    width: int


@dataclass(frozen=True)
class IngestionBuildContext:
    hparams: Any
    direct_real_dtype_provider: Callable[[], torch.dtype] | None
    max_concat_tensors: int
    add_ingestion_position: bool
    load_pretrained: bool
    projections: dict[str, Any] = field(default_factory=dict)
    image_encoders: dict[str, Any] = field(default_factory=dict)

    @property
    def position_capacity(self) -> int:
        # A generated prefix may occupy item index T, just beyond the history.
        return self.hparams.window_view.context_length + int(
            self.hparams.tokens_per_item > 1
        )


@dataclass(frozen=True)
class IngestionHandler:
    resolve_columns: Callable[[Any, Any, bool], tuple[list[str], Optional[Any]]]
    validate: Callable[[Any, str, list[str], Any, Optional[Any]], None]
    build: Callable[
        [ResolvedIngestionBranch, IngestionBuildContext], BaseFeatureIngestion
    ]


@beartype
def _layout_for_config(hparams: Any, config: Any) -> Any:
    if hparams.feature_layout is None:
        raise ValueError(
            f"Ingestion layout {config.layout!r} requires top-level feature_layout"
        )
    if config.layout not in hparams.feature_layout:
        raise ValueError(f"Unknown feature_layout {config.layout!r}")
    return hparams.feature_layout[config.layout]


@beartype
def _flat_columns_for_config(
    hparams: Any,
    config: Any,
    allow_default_columns: bool,
) -> tuple[list[str], Optional[Any]]:
    columns = config.columns
    if columns is None:
        if not allow_default_columns:
            raise ValueError(f"{config.type} ingestion branches must configure columns")
        columns = hparams.input_columns
    return list(columns), None


@beartype
def _grouped_columns_for_config(
    hparams: Any,
    config: Any,
    allow_default_columns: bool,
) -> tuple[list[str], Optional[Any]]:
    _ = hparams, allow_default_columns
    return (
        [
            column
            for group_columns in config.groups.values()
            for column in group_columns
        ],
        None,
    )


@beartype
def _structured_columns_for_config(
    hparams: Any,
    config: Any,
    allow_default_columns: bool,
) -> tuple[list[str], Optional[Any]]:
    _ = allow_default_columns
    layout = _layout_for_config(hparams, config)
    if missing := set(config.image_cells) - set(layout.columns):
        raise InputError(
            f"Structured image cells are outside layout: {brief(sorted(missing))}"
        )
    return [
        column for column in layout.columns if column not in config.image_cells
    ], layout


@beartype
def _validate_ingestion_columns(hparams: Any, usage: str, columns: list[str]) -> None:
    missing_columns = set(columns) - set(hparams.input_columns)
    if missing_columns:
        raise InputError(
            f"{usage} references unknown input columns: {brief(sorted(missing_columns))}"
        )

    auxiliary_columns = set(hparams.ingestion.auxiliary_input_columns)
    consumed_auxiliary_columns = set(columns) & auxiliary_columns
    if consumed_auxiliary_columns:
        raise InputError(
            f"{usage} consumes auxiliary input columns: "
            f"{brief(sorted(consumed_auxiliary_columns))}"
        )

    typed_columns = set(hparams.categorical_columns) | set(hparams.real_columns)
    untyped_columns = set(columns) - typed_columns
    if untyped_columns:
        raise InputError(
            f"{usage} references columns that must be declared in "
            f"categorical_columns or real_columns: {brief(sorted(untyped_columns))}"
        )


@beartype
def _validate_embedding_config(
    hparams: Any,
    usage: str,
    columns: list[str],
    config: Any,
    layout: Optional[Any],
) -> None:
    _ = layout
    categorical_columns, real_columns = _split_columns(
        columns, hparams.categorical_columns, hparams.real_columns
    )
    feature_embedding_dims = config.feature_embedding_dims
    if feature_embedding_dims is not None and set(feature_embedding_dims) != set(
        columns
    ):
        raise InputError(
            f"{usage} feature_embedding_dims must contain exactly its input "
            f"columns. {field_diff(columns, feature_embedding_dims)}"
        )

    if feature_embedding_dims is not None:
        embedding_dim = sum(feature_embedding_dims.values())
        if embedding_dim != config.output_dim:
            raise ValueError(
                f"{usage} feature_embedding_dims sum ({embedding_dim}) must "
                f"equal output_dim ({config.output_dim})"
            )
        return

    if categorical_columns and real_columns:
        raise ValueError(
            f"{usage} must configure feature_embedding_dims when both real "
            "and categorical variables are present."
        )
    if real_columns and config.output_dim < len(real_columns):
        raise ValueError(
            f"{usage} output_dim ({config.output_dim}) must be at least the "
            f"number of real variables ({len(real_columns)})."
        )
    if categorical_columns and config.output_dim < 2 * len(categorical_columns):
        raise InputError(
            f"{usage} output_dim ({config.output_dim}) must be at least twice "
            f"the number of categorical variables ({len(categorical_columns)}: "
            f"{brief(categorical_columns)})."
        )


@beartype
def _validate_passthrough_config(
    hparams: Any,
    usage: str,
    columns: list[str],
    config: Any,
    layout: Optional[Any],
) -> None:
    _ = config, layout
    categorical_columns, real_columns = _split_columns(
        columns, hparams.categorical_columns, hparams.real_columns
    )
    if categorical_columns:
        raise InputError(
            f"{usage} type 'passthrough' only supports real columns; "
            f"got categorical columns {brief(categorical_columns)}"
        )
    if not real_columns:
        raise ValueError(f"{usage} type 'passthrough' requires real columns")


@beartype
def _validate_structured_config(
    hparams: Any,
    usage: str,
    columns: list[str],
    config: Any,
    layout: Optional[Any],
) -> None:
    _ = hparams, columns
    if layout is None:
        raise ValueError(f"{usage} requires a resolved feature layout")
    result_dim = config.output_dim
    unknown_axes = [
        axis for axis in config.axis_embeddings.axes if axis not in layout.axes
    ]
    if unknown_axes:
        raise ValueError(
            "Structured ingestion axis_embeddings references unavailable axes: "
            f"{unknown_axes}"
        )
    if (
        config.axis_embeddings.type == "rope"
        and (config.cell_dim or result_dim) % 2 != 0
    ):
        raise ValueError(
            "Structured ingestion axis_embeddings type 'rope' requires an even "
            "cell_dim/output_dim"
        )

    shape = AxisShape(tuple(layout.axes), config.cell_dim or result_dim)
    for block in config.processing_blocks:
        shape = STRUCTURED_BLOCK_HANDLERS[block.type].resolve(block, shape)

    if shape.channel_dim != result_dim:
        raise ValueError(
            "Structured ingestion processing_blocks must produce output_dim "
            f"{result_dim}, got {shape.channel_dim}"
        )


@beartype
def _validate_temporal_conv_config(
    hparams: Any,
    usage: str,
    columns: list[str],
    config: Any,
    layout: Optional[Any],
) -> None:
    if config.base_ingestion == "embedding":
        _validate_embedding_config(hparams, usage, columns, config, layout)
    else:
        _validate_passthrough_config(hparams, usage, columns, config, layout)


@beartype
def _validate_noop(
    hparams: Any,
    usage: str,
    columns: list[str],
    config: Any,
    layout: Optional[Any],
) -> None:
    _ = hparams, usage, columns, config, layout


def horizontal_group_columns(
    interface: ResolvedModelInterface,
) -> tuple[tuple[str, ...], ...]:
    """Resolve grouped and structured columns using the same leaf contracts as compilation."""
    ingestion = interface.ingestion
    if ingestion.type != "horizontal":
        raise ValueError("Expected horizontal ingestion")
    groups = []
    for group in ingestion.groups:
        if isinstance(group, list):
            groups.append(tuple(group))
            continue
        columns = []
        for leaf in ingestion_leaves(group):
            handler = INGESTION_HANDLERS[leaf.type]
            names, _ = handler.resolve_columns(interface, leaf, False)
            columns.extend(names)
        groups.append(tuple(dict.fromkeys(columns)))
    return tuple(groups)


@beartype
def resolve_ingestion_plan(
    hparams: ResolvedModelInterface,
    architecture: BackboneArchitectureConfig,
    *,
    causal_attention: bool | None = None,
) -> ResolvedIngestionBranch:
    """Lower the public union/dictionary syntax into one validated plan."""
    ingestion_spec = hparams.ingestion
    if causal_attention is None:
        objective = hparams.window_view.objective
        causal_attention = (
            objective is not None
            and get_objective_class(objective).uses_causal_attention
        )
    transformer_input_width = architecture.model_dim - int(
        architecture.position_encoding.type == "range_concat"
    )
    from sequifier.config.depth_layout import DepthLayoutRegistryModel

    layouts: DepthLayoutRegistryModel | None = hparams.depth_layouts
    if layouts is None:
        layouts = DepthLayoutRegistryModel()

    shared_encoders = {}

    def resolve_group(config, index, group, path):
        width = architecture.model_dim
        if isinstance(group, list):
            group = EmbeddingIngestionConfig(
                columns=group,
                output_dim=width,
                feature_embedding_dims=_feature_dims_for_columns(config, group),
                dropout=config.dropout,
            )
        elif group.type == "composite" and group.output_dim is None:
            group = group.model_copy(update={"output_dim": width})
        usage = f"{path}.groups[{index}] (model_dim={width})"
        if group.output_dim != width:
            raise ValueError(f"{usage}: output_dim must equal model_dim")
        child = resolve(group, str(index), usage)
        if group.type != "embedding" and len(config.groups) > 1:
            # A nonlinear token cannot be split into additive cached and rolling parts.
            partitions = {
                hparams.generation_inputs.get(key) == "observed_history"
                for key in child.inputs
            }
            if len(partitions) > 1:
                raise ValueError(
                    f"{usage}: observed_history must cover the entire non-embedding group"
                )
        return child

    def resolve(config, name, path, root=False):
        if config.type in {"composite", "horizontal"}:
            if config.type == "horizontal":
                if hparams.window_view.objective != "bert" and not causal_attention:
                    raise ValueError(
                        "Horizontal forward prediction requires causal attention"
                    )
                width = architecture.model_dim
                children = tuple(
                    resolve_group(config, index, group, path)
                    for index, group in enumerate(config.groups)
                )
            else:
                if not root and config.output_dim is None:
                    raise ValueError(f"{path}: nested composites require output_dim")
                width = config.output_dim or transformer_input_width
                children = tuple(
                    resolve(child, key, f"{path}.branches.{key}")
                    for key, child in config.branches.items()
                )
            consumed = set()
            for child in children:
                overlap = consumed.intersection(child.columns)
                if overlap and config.type == "horizontal":
                    raise InputError(
                        f"{path}: horizontal groups share columns {brief(sorted(overlap))}"
                    )
                if overlap and not config.allow_shared_columns:
                    raise InputError(
                        f"{path}: branches share columns {brief(sorted(overlap))}; set allow_shared_columns here"
                    )
                consumed.update(child.columns)
            if consumed.intersection(config.auxiliary_input_columns):
                raise ValueError(f"{path}: auxiliary columns cannot be consumed")
            if not root and (
                config.allow_unused_input_columns or config.auxiliary_input_columns
            ):
                raise ValueError(
                    f"{path}: unused/auxiliary column policies belong to the ingestion root"
                )
            columns = list(
                dict.fromkeys(c for child in children for c in child.columns)
            )
            categorical, real = _split_columns(
                columns, hparams.categorical_columns, hparams.real_columns
            )
            return ResolvedIngestionBranch(
                name,
                config,
                tuple(columns),
                tuple(categorical),
                tuple(real),
                width,
                path,
                children=children,
            )
        if not root and (
            config.allow_unused_input_columns or config.auxiliary_input_columns
        ):
            raise ValueError(
                f"{path}: unused/auxiliary column policies belong to the ingestion root"
            )
        handler = INGESTION_HANDLERS.get(config.type)
        if handler is None:
            raise ValueError(f"Unknown ingestion type: {config.type}")
        if config.type == "temporal_conv" and causal_attention:
            if not config.causal:
                raise ValueError(
                    f"{path}: temporal_conv must be causal for causal attention"
                )
            if config.orientation == "within_column":
                raise ValueError(
                    f"{path}: temporal_conv orientation 'within_column' "
                    "is incompatible with causal attention"
                )
        columns, layout = handler.resolve_columns(hparams, config, root)
        if (
            config.type in {"images", "passthrough"}
            and config.shared_encoder is not None
        ):
            key = config.shared_encoder
            signature = (
                config.encoder if config.type == "images" else len(columns),
                config.output_dim,
            )
            if shared_encoders.setdefault(key, signature) != signature:
                raise ValueError(
                    f"{path}: shared_encoder {key!r} requires matching encoder and output_dim"
                )
        _validate_ingestion_columns(hparams, path, columns)
        if config.type != "depth_transformer" and any(
            layouts.is_deep_column(c) for c in columns
        ):
            raise ValueError(f"{path}: flat ingestion cannot consume depth features")
        handler.validate(hparams, path, columns, config, layout)
        categorical, real = _split_columns(
            columns, hparams.categorical_columns, hparams.real_columns
        )
        return ResolvedIngestionBranch(
            name,
            config,
            tuple(columns),
            tuple(categorical),
            tuple(real),
            config.output_dim,
            path,
            layout,
        )

    root = resolve(ingestion_spec, None, "model.ingestion", root=True)
    unused = set(hparams.input_columns) - set(root.columns)
    unexpected = unused - set(ingestion_spec.auxiliary_input_columns)
    if unexpected and not ingestion_spec.allow_unused_input_columns:
        raise InputError(
            f"model.ingestion must consume every input column; unused columns: {brief(sorted(unexpected))}"
        )
    if unused and ingestion_spec.allow_unused_input_columns:
        logger.warning(f"model.ingestion unused columns: {sorted(unused)}")
    return root


@beartype
def _common_branch_kwargs(
    branch: ResolvedIngestionBranch, context: IngestionBuildContext
) -> dict[str, Any]:
    return {
        "categorical_columns": list(branch.categorical_columns),
        "real_columns": list(branch.real_columns),
        "n_classes": context.hparams.n_classes,
        "context_length": context.position_capacity,
        "add_ingestion_position": context.add_ingestion_position,
        "dropout": branch.config.dropout,
    }


@beartype
def _build_embedding_handler(
    branch: ResolvedIngestionBranch, context: IngestionBuildContext
) -> BaseFeatureIngestion:
    feature_embedding_dims = _feature_dims_for_columns(
        branch.config, list(branch.columns)
    )
    return EmbeddingFeatureIngestion(
        categorical_columns=list(branch.categorical_columns),
        real_columns=list(branch.real_columns),
        n_classes=context.hparams.n_classes,
        context_length=context.position_capacity,
        total_embedding_dim=None
        if feature_embedding_dims is not None
        else branch.width,
        feature_embedding_dims=feature_embedding_dims,
        add_ingestion_position=context.add_ingestion_position,
        dropout=branch.config.dropout,
        hashing={
            column: context.hparams.categorical_hashing[column]
            for column in branch.categorical_columns
            if column in context.hparams.categorical_hashing
        },
        embedding_dim=branch.width,
        max_concat_tensors=context.max_concat_tensors,
    )


@beartype
def _build_passthrough_module(
    branch: ResolvedIngestionBranch,
    context: IngestionBuildContext,
    *,
    projection_dim: int,
) -> PassthroughFeatureIngestion:
    return PassthroughFeatureIngestion(
        real_columns=list(branch.real_columns),
        context_length=context.position_capacity,
        add_ingestion_position=context.add_ingestion_position,
        dropout=branch.config.dropout,
        projection_dim=projection_dim,
        direct_real_dtype_provider=context.direct_real_dtype_provider,
        max_concat_tensors=context.max_concat_tensors,
    )


@beartype
def _build_passthrough_handler(
    branch: ResolvedIngestionBranch, context: IngestionBuildContext
) -> BaseFeatureIngestion:
    module = _build_passthrough_module(branch, context, projection_dim=branch.width)
    key = branch.config.shared_encoder
    if key is not None:
        if module.output_projection_layer is None:
            raise ValueError("shared_encoder requires a passthrough projection")
        module.output_projection_layer = context.projections.setdefault(
            key, module.output_projection_layer
        )
    return module


@beartype
def _build_temporal_conv_handler(
    branch: ResolvedIngestionBranch, context: IngestionBuildContext
) -> BaseFeatureIngestion:
    if branch.config.base_ingestion == "embedding":
        base_ingestion = _build_embedding_handler(branch, context)
        base_width = branch.width
    else:
        base_width = len(branch.real_columns)
        base_ingestion = _build_passthrough_module(
            branch, context, projection_dim=base_width
        )
    return TemporalConvFeatureIngestion(
        base_ingestion=base_ingestion,
        base_ingestion_width=base_width,
        channels=branch.width,
        kernel_size=branch.config.kernel_size,
        dilation_schedule=branch.config.dilation_schedule,
        causal=branch.config.causal,
        activation=branch.config.activation,
        dropout=branch.config.dropout,
        post_conv_normalization=branch.config.post_conv_normalization,
        orientation=branch.config.orientation,
        context_length=context.hparams.window_view.context_length,
    )


@beartype
def _build_feature_pool_handler(
    branch: ResolvedIngestionBranch, context: IngestionBuildContext
) -> BaseFeatureIngestion:
    return FeaturePoolFeatureIngestion(
        columns=list(branch.columns),
        token_dim=branch.width,
        **_common_branch_kwargs(branch, context),
    )


@beartype
def _build_grouped_handler(
    branch: ResolvedIngestionBranch, context: IngestionBuildContext
) -> BaseFeatureIngestion:
    return GroupedFeatureIngestion(
        groups=branch.config.groups,
        token_dim=branch.width,
        **_common_branch_kwargs(branch, context),
    )


@beartype
def _build_siamese_handler(
    branch: ResolvedIngestionBranch, context: IngestionBuildContext
) -> BaseFeatureIngestion:
    return SiameseFeatureIngestion(
        columns=list(branch.columns),
        token_dim=branch.width,
        **_common_branch_kwargs(branch, context),
    )


@beartype
def _build_structured_handler(
    branch: ResolvedIngestionBranch, context: IngestionBuildContext
) -> BaseFeatureIngestion:
    return StructuredFeatureIngestion(
        layout=branch.layout,
        result_dim=branch.width,
        cell_dim=branch.config.cell_dim,
        axis_embeddings=branch.config.axis_embeddings,
        processing_blocks=branch.config.processing_blocks,
        image_cells=branch.config.image_cells,
        image_encoder_config=branch.config.image_encoder,
        image_frame_pooling=branch.config.image_frame_pooling,
        load_pretrained=context.load_pretrained,
        **_common_branch_kwargs(branch, context),
    )


def _image_columns(hparams, config, allow_default_columns):
    missing = set(config.views) - set(hparams.image_sources)
    if missing:
        raise InputError(f"Unknown image views: {brief(sorted(missing))}")
    return [], None


def _build_image_handler(branch, context):
    from sequifier.model.images import ImageFeatureIngestion

    key = branch.config.shared_encoder
    module = ImageFeatureIngestion(
        branch.config,
        context.position_capacity,
        context.add_ingestion_position,
        context.load_pretrained,
        shared_encoder=context.image_encoders.get(key),
    )
    if key is not None:
        context.image_encoders[key] = module.encoder.encoder
    return module


def _depth_columns(hparams, config, allow_default_columns):
    from sequifier.config.depth_layout import DepthLayoutRegistryModel

    layouts: DepthLayoutRegistryModel | None = hparams.depth_layouts
    if layouts is None:
        layouts = DepthLayoutRegistryModel()
    if config.layout not in layouts:
        raise ValueError(f"Unknown depth layout {config.layout!r}")
    layout = layouts[config.layout]
    if not set(config.columns) <= set(layout.columns):
        raise ValueError("Depth ingestion columns must belong to its named layout")
    return list(config.columns), layout


def _validate_depth(hparams, usage, columns, config, layout):
    from sequifier.model.ingestions import get_feature_embedding_dims

    categorical, real = _split_columns(
        columns, hparams.categorical_columns, hparams.real_columns
    )
    if config.feature_embedding_dims is None:
        get_feature_embedding_dims(
            config.architecture.model_dim,
            categorical,
            real,
            hparams.n_classes,
        )


def _build_depth(branch, context):
    from sequifier.model.depth_ingestion import DepthTransformerIngestion

    return DepthTransformerIngestion(
        config=branch.config,
        layout=branch.layout,
        categorical_columns=list(branch.categorical_columns),
        real_columns=list(branch.real_columns),
        n_classes=context.hparams.n_classes,
        context_length=context.hparams.window_view.context_length,
        add_ingestion_position=context.add_ingestion_position,
    )


INGESTION_HANDLERS: dict[str, IngestionHandler] = {
    "images": IngestionHandler(_image_columns, _validate_noop, _build_image_handler),
    "depth_transformer": IngestionHandler(
        _depth_columns, _validate_depth, _build_depth
    ),
    "embedding": IngestionHandler(
        _flat_columns_for_config,
        _validate_embedding_config,
        _build_embedding_handler,
    ),
    "passthrough": IngestionHandler(
        _flat_columns_for_config,
        _validate_passthrough_config,
        _build_passthrough_handler,
    ),
    "temporal_conv": IngestionHandler(
        _flat_columns_for_config,
        _validate_temporal_conv_config,
        _build_temporal_conv_handler,
    ),
    "feature_pool": IngestionHandler(
        _flat_columns_for_config,
        _validate_noop,
        _build_feature_pool_handler,
    ),
    "grouped": IngestionHandler(
        _grouped_columns_for_config,
        _validate_noop,
        _build_grouped_handler,
    ),
    "siamese": IngestionHandler(
        _flat_columns_for_config,
        _validate_noop,
        _build_siamese_handler,
    ),
    "structured": IngestionHandler(
        _structured_columns_for_config,
        _validate_structured_config,
        _build_structured_handler,
    ),
}


@beartype
def compile_feature_ingestion(
    *,
    hparams: ResolvedModelInterface,
    architecture: BackboneArchitectureConfig,
    direct_real_dtype_provider: Callable[[], torch.dtype] | None,
    max_concat_tensors: int,
    load_pretrained: bool = True,
    causal_attention: bool | None = None,
) -> BuiltIngestion:
    root = resolve_ingestion_plan(
        hparams, architecture, causal_attention=causal_attention
    )
    context = IngestionBuildContext(
        hparams=hparams,
        direct_real_dtype_provider=direct_real_dtype_provider,
        max_concat_tensors=max_concat_tensors,
        add_ingestion_position=(
            architecture.position_encoding.type == "learned"
            and architecture.position_encoding_scope == "per_feature"
        ),
        load_pretrained=load_pretrained,
    )

    def build(branch, inherited_seed=None, path=()):
        seed = branch.config.initialization_seed
        if seed is not None:
            inherited_seed, path = seed, ()
        elif (
            branch.config.type in {"images", "passthrough"}
            and branch.config.shared_encoder
        ):
            # Aliases inherit one deterministic seed regardless of their group index.
            path = ("shared_encoder", branch.config.shared_encoder)
        if branch.config.type == "horizontal" and len(branch.children) == 1:
            # Preserve a single component's ordinary seed and parameter names.
            module = build(branch.children[0], inherited_seed, path)
            if isinstance(branch.config.groups[0], list):
                module.initialization_config = branch.config
            return module
        with isolated_initialization(derived_seed(inherited_seed, path, "constructor")):
            if branch.config.type == "horizontal":
                module = HorizontalFeatureIngestion(
                    [
                        build(child, inherited_seed, path + (str(child.name),))
                        for child in branch.children
                    ],
                    [child.inputs for child in branch.children],
                    branch.width,
                )
            elif branch.children:
                children = {
                    str(child.name): build(
                        child, inherited_seed, path + (str(child.name),)
                    )
                    for child in branch.children
                }
                module = CompositeFeatureIngestion(
                    branches=children,
                    branch_widths={
                        str(child.name): child.width for child in branch.children
                    },
                    merge_type=branch.config.merge.type,
                    merge_dim=branch.width,
                    merge_softmax=branch.config.merge.softmax,
                )
            else:
                module = INGESTION_HANDLERS[branch.config.type].build(branch, context)
        module.initialization_config = branch.config
        module.initialization_seed = derived_seed(inherited_seed, path, "initializer")
        return module

    return BuiltIngestion(build(root), root.width)
