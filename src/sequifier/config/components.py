"""Reusable configuration components shared by training and artifacts."""

import math
from itertools import product
from typing import Annotated, Any, Literal, Optional, TypeAlias, Union

from pydantic import (
    AfterValidator,
    ConfigDict,
    Field,
    RootModel,
    StrictInt,
    StrictStr,
    field_validator,
    model_serializer,
    model_validator,
)

from sequifier.config.identifiers import validate_module_dict_key
from sequifier.config.initialization_config import ModelInitializationConfig
from sequifier.config.naming import ConfigModel, SeedInteger, directory_name
from sequifier.config.probabilities import ProbabilityDistribution
from sequifier.diagnostics import InputError, brief
from sequifier.typechecking import beartype

AnyType = str | int | float
NextOccurrenceTargetValue: TypeAlias = StrictInt | StrictStr


class CartesianLayoutModel(ConfigModel):
    """Reusable coordinate annotation for flat feature columns."""

    axes: dict[str, list[AnyType]] = Field(..., min_length=1)
    columns: dict[str, dict[str, AnyType]] = Field(..., min_length=1)

    @model_validator(mode="after")
    @beartype
    def validate_cartesian(self):
        axis_names = list(self.axes)

        for axis, values in self.axes.items():
            if not values:
                raise ValueError(
                    f"Layout axis {axis!r} must contain at least one value"
                )
            if len(values) != len(set(values)):
                raise ValueError(
                    f"Layout axis {axis!r} cannot contain duplicate values"
                )

        coordinate_tuples = set()
        for column_name, coordinates in self.columns.items():
            if set(coordinates) != set(axis_names):
                raise ValueError(
                    f"Layout column {column_name!r} must define every axis"
                )

            coordinate_tuple = tuple(coordinates[axis] for axis in axis_names)
            if coordinate_tuple in coordinate_tuples:
                raise ValueError(
                    f"Duplicate cartesian coordinate tuple: {coordinate_tuple!r}"
                )
            coordinate_tuples.add(coordinate_tuple)

            for axis, value in coordinates.items():
                if value not in self.axes[axis]:
                    raise ValueError(
                        f"Layout column {column_name!r} has value {value!r} "
                        f"outside axis {axis!r}"
                    )

        expected_tuples = set(product(*(self.axes[axis] for axis in axis_names)))
        if coordinate_tuples != expected_tuples:
            raise ValueError("cartesian layouts must contain every coordinate")

        return self


class FeatureLayoutRegistryModel(RootModel[dict[str, CartesianLayoutModel]]):
    """Top-level registry of reusable feature layouts."""

    root: dict[str, CartesianLayoutModel] = Field(..., min_length=1)

    @beartype
    def items(self):
        return self.root.items()

    @beartype
    def __contains__(self, key: str) -> bool:
        return key in self.root

    @beartype
    def __getitem__(self, key: str) -> CartesianLayoutModel:
        return self.root[key]


class IngestionComponentBase(ConfigModel):
    """Settings shared by every feature-ingestion component."""

    initialization_seed: Optional[StrictInt] = Field(default=None, ge=0, le=2**63 - 1)
    allow_shared_columns: bool = False
    allow_unused_input_columns: bool = False
    auxiliary_input_columns: list[str] = Field(default_factory=list)
    dropout: float = Field(0.0, ge=0.0, lt=1.0)
    initialization: ModelInitializationConfig = Field(
        default_factory=ModelInitializationConfig
    )

    @field_validator("auxiliary_input_columns")
    @classmethod
    @beartype
    def validate_auxiliary_input_columns(cls, value):
        _validate_column_list_unique(value, "model.ingestion.auxiliary_input_columns")
        return value

    @model_serializer(mode="wrap")
    def serialize_optional_seed(self, serializer):
        values = serializer(self)
        if self.initialization_seed is None:
            values.pop("initialization_seed", None)
        if values.get("type") == "composite" and values.get("output_dim") is None:
            values.pop("output_dim", None)
        if values.get("shared_encoder") is None:
            values.pop("shared_encoder", None)
        return values


class MultiHashEmbeddingConfig(ConfigModel):
    """Embed one categorical variable through independent hash tables."""

    type: Literal["multi_hash"]
    num_buckets: int = Field(..., gt=0)
    num_hashes: int = Field(..., ge=1)
    seed: StrictInt = Field(default=0, ge=0, le=2**63 - 1)


class QRHashEmbeddingConfig(ConfigModel):
    """Embed one categorical variable with quotient and remainder tables."""

    type: Literal["qr"]
    num_buckets: int = Field(..., gt=0)
    num_hashes: Literal[2] = 2


CategoricalHashingConfig = Annotated[
    Union[MultiHashEmbeddingConfig, QRHashEmbeddingConfig],
    Field(discriminator="type"),
]


class EmbeddingIngestionConfig(IngestionComponentBase):
    """Use the existing flat-column embedding path."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["embedding"] = "embedding"
    columns: Optional[list[str]] = Field(default=None, min_length=1)
    output_dim: int = Field(..., gt=0)
    feature_embedding_dims: Optional[dict[str, int]] = None

    @field_validator("columns")
    @classmethod
    @beartype
    def validate_columns(cls, v):
        if v is not None:
            _validate_column_list_unique(v, "embedding ingestion columns")
        return v

    @field_validator("feature_embedding_dims")
    @classmethod
    @beartype
    def validate_feature_embedding_dims(cls, v):
        _validate_feature_embedding_dims(v, "embedding feature_embedding_dims")
        return v


def horizontal_length(context_length: int, groups: int, bert: bool) -> int:
    """Reserve the history and the prefix of the final next-item prediction."""
    return context_length * groups + (0 if bert else groups - 1)


class HorizontalIngestionConfig(IngestionComponentBase):
    """One token per component. A column list denotes an embedding component."""

    type: Literal["horizontal"]
    groups: list[
        Union[Annotated[list[str], Field(min_length=1)], "IngestionComponentConfig"]
    ] = Field(min_length=1)
    feature_embedding_dims: dict[str, StrictInt] | None = None

    @model_validator(mode="after")
    def validate_groups(self):
        columns = []
        for group in self.groups:
            if isinstance(group, list):
                columns.extend(group)
            elif group.type == "horizontal":
                raise ValueError(
                    "horizontal ingestion must be the root of an interface"
                )
        _validate_column_list_unique(columns, "horizontal ingestion groups")
        dims = self.feature_embedding_dims
        if dims is not None:
            _validate_feature_embedding_dims(dims, "horizontal feature_embedding_dims")
            if set(dims) != set(columns):
                raise ValueError(
                    "horizontal feature_embedding_dims must cover exactly the column-list groups"
                )
        return self


class PassthroughIngestionConfig(IngestionComponentBase):
    """Pass real-valued columns through without per-feature encoders."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["passthrough"]
    shared_encoder: str | None = Field(default=None, min_length=1)
    columns: Optional[list[str]] = Field(default=None, min_length=1)
    output_dim: int = Field(..., gt=0)

    @field_validator("columns")
    @classmethod
    @beartype
    def validate_columns(cls, v):
        if v is not None:
            _validate_column_list_unique(v, "passthrough ingestion columns")
        return v


class FeaturePoolIngestionConfig(IngestionComponentBase):
    """Encode columns as feature tokens before pooling to one time token."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["feature_pool"]
    columns: list[str] = Field(..., min_length=1)
    output_dim: int = Field(..., gt=0)

    @field_validator("columns")
    @classmethod
    @beartype
    def validate_columns(cls, v):
        _validate_column_list_unique(v, "feature_pool ingestion columns")
        return v


class GroupedIngestionConfig(IngestionComponentBase):
    """Encode configured column groups and merge them within one branch."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["grouped"]
    output_dim: int = Field(..., gt=0)
    groups: dict[str, list[str]] = Field(..., min_length=1)

    @model_validator(mode="after")
    @beartype
    def validate_groups(self):
        grouped_columns = []
        for group_name, columns in self.groups.items():
            validate_module_dict_key(
                group_name, f"grouped ingestion group {group_name!r}"
            )
            if not columns:
                raise ValueError(
                    f"grouped ingestion group {group_name!r} must contain columns"
                )
            _validate_column_list_unique(
                columns, f"grouped ingestion group {group_name!r}"
            )
            grouped_columns.extend(columns)

        _validate_column_list_unique(grouped_columns, "grouped ingestion columns")
        return self


class SiameseIngestionConfig(IngestionComponentBase):
    """Apply one shared scalar encoder across the branch columns."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["siamese"]
    columns: list[str] = Field(..., min_length=1)
    output_dim: int = Field(..., gt=0)

    @field_validator("columns")
    @classmethod
    @beartype
    def validate_columns(cls, v):
        _validate_column_list_unique(v, "siamese ingestion columns")
        return v


class TemporalConvIngestionConfig(IngestionComponentBase):
    """Encode columns, then apply Conv1D over the time axis."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["temporal_conv"]
    columns: list[str] = Field(..., min_length=1)
    output_dim: int = Field(..., gt=0)
    base_ingestion: Literal["embedding", "passthrough"] = "embedding"
    feature_embedding_dims: Optional[dict[str, int]] = None
    kernel_size: int = Field(3, gt=0)
    dilation: int | list[int] = 1
    num_layers: int = Field(1, gt=0)
    causal: bool = True
    activation: Literal["relu", "gelu", "silu"] = "gelu"
    dropout: float = Field(0.0, ge=0.0, lt=1.0)
    post_conv_normalization: Literal["layer_norm", "rmsnorm", "none"] = "layer_norm"
    orientation: Literal["within_column", "within_item_position"] = (
        "within_item_position"
    )

    @model_validator(mode="before")
    @classmethod
    @beartype
    def default_num_layers_from_dilation_schedule(cls, values):
        if not isinstance(values, dict):
            return values
        dilation = values.get("dilation")
        if isinstance(dilation, list) and "num_layers" not in values:
            values = dict(values)
            values["num_layers"] = len(dilation)
        return values

    @model_validator(mode="after")
    @beartype
    def validate_temporal_conv(self):
        _validate_column_list_unique(self.columns, "temporal_conv ingestion columns")
        _validate_feature_embedding_dims(
            self.feature_embedding_dims, "temporal_conv feature_embedding_dims"
        )
        if self.base_ingestion == "passthrough" and self.feature_embedding_dims:
            raise ValueError(
                "temporal_conv feature_embedding_dims is only valid when "
                "base_ingestion is 'embedding'"
            )
        if isinstance(self.dilation, list):
            invalid_dilation_values = [d for d in self.dilation if d <= 0]
            if invalid_dilation_values:
                raise ValueError(
                    "temporal_conv dilation schedule must contain positive "
                    f"integers: {invalid_dilation_values}"
                )
            if len(self.dilation) != self.num_layers:
                raise ValueError(
                    "temporal_conv dilation schedule length must equal "
                    f"num_layers: {len(self.dilation)} != {self.num_layers}"
                )
        elif self.dilation <= 0:
            raise ValueError("temporal_conv dilation must be positive")
        if not self.causal and self.kernel_size % 2 == 0:
            raise ValueError(
                "temporal_conv kernel_size must be odd when causal is false"
            )
        return self

    @property
    @beartype
    def dilation_schedule(self) -> list[int]:
        if isinstance(self.dilation, list):
            return self.dilation
        return [self.dilation] * self.num_layers


class AxisProjectionBlockModel(ConfigModel):
    """Flatten configured cartesian axes and project them with a linear layer."""

    type: Literal["axis_projection"]
    axes: list[str] = Field(..., min_length=1)
    output_dim: int = Field(..., gt=0)
    unshared_axes: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    @beartype
    def validate_axes_unique(self):
        _validate_axis_list_unique(self.axes, "axes")
        _validate_axis_list_unique(self.unshared_axes, "unshared_axes")
        return self


class AxisConvBlockModel(ConfigModel):
    """Sweep a native 1D/2D/3D convolution over configured cartesian axes."""

    type: Literal["axis_conv"]
    axes: list[str] = Field(..., min_length=1, max_length=3)
    output_dim: int = Field(..., gt=0)
    kernel_size: int = Field(3, gt=0)
    unshared_axes: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    @beartype
    def validate_axes_unique(self):
        _validate_axis_list_unique(self.axes, "axes")
        _validate_axis_list_unique(self.unshared_axes, "unshared_axes")
        if self.kernel_size % 2 == 0:
            raise ValueError("axis_conv kernel_size must be odd to preserve axis sizes")
        return self


class AxisAttentionBlockModel(ConfigModel):
    """Apply self-attention over one or more configured cartesian axes."""

    type: Literal["axis_attention"]
    axes: list[str] = Field(..., min_length=1)
    output_dim: int = Field(..., gt=0)
    num_heads: int = Field(1, gt=0)
    dropout: float = Field(0.0, ge=0.0, lt=1.0)
    unshared_axes: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    @beartype
    def validate_axes_unique(self):
        _validate_axis_list_unique(self.axes, "axes")
        _validate_axis_list_unique(self.unshared_axes, "unshared_axes")
        if self.output_dim % self.num_heads != 0:
            raise ValueError("axis_attention output_dim must be divisible by num_heads")
        return self


class AxisPoolBlockModel(ConfigModel):
    """Reduce configured cartesian axes without changing the channel dimension."""

    type: Literal["axis_pool"]
    axes: list[str] = Field(..., min_length=1)
    pooling: Literal["mean", "sum", "max"] = "mean"

    @model_validator(mode="after")
    @beartype
    def validate_axes_unique(self):
        _validate_axis_list_unique(self.axes, "axes")
        return self


StructuredProcessingBlock = Annotated[
    Union[
        AxisProjectionBlockModel,
        AxisConvBlockModel,
        AxisAttentionBlockModel,
        AxisPoolBlockModel,
    ],
    Field(discriminator="type"),
]


@beartype
def _validate_axis_list_unique(axes: list[str], field_name: str) -> None:
    if len(axes) != len(set(axes)):
        raise ValueError(f"{field_name} cannot contain duplicate axes")


@beartype
def _validate_column_list_unique(columns: list[str], field_name: str) -> None:
    if len(columns) != len(set(columns)):
        raise ValueError(f"{field_name} cannot contain duplicate columns")


@beartype
def _validate_feature_embedding_dims(
    feature_embedding_dims: Optional[dict[str, int]], field_name: str
) -> None:
    if feature_embedding_dims is None:
        return
    invalid_dims = {
        column: dim for column, dim in feature_embedding_dims.items() if dim <= 0
    }
    if invalid_dims:
        raise ValueError(f"{field_name} values must be positive: {invalid_dims}")


class AxisEmbeddingModel(ConfigModel):
    """Optional positional encoding for cartesian layout axes."""

    type: Literal["none", "learned", "rope"] = "none"
    axes: list[str] = Field(default_factory=list)
    rope_theta: float = Field(default=10000.0, gt=0.0)

    @field_validator("type", mode="before")
    @classmethod
    @beartype
    def normalize_type(cls, v):
        if v is None:
            return "none"
        if isinstance(v, str):
            return v.lower()
        return v

    @model_validator(mode="after")
    @beartype
    def validate_axes(self):
        _validate_axis_list_unique(self.axes, "axis_embeddings.axes")
        if self.type == "none" and self.axes:
            raise ValueError("axis_embeddings.axes must be empty when type is 'none'")
        if self.type != "none" and not self.axes:
            raise ValueError(
                "axis_embeddings.axes must contain at least one axis unless type is 'none'"
            )
        return self


class StructuredIngestionConfig(IngestionComponentBase):
    """Consume a top-level cartesian layout."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["structured"]
    layout: str
    output_dim: int = Field(..., gt=0)
    cell_dim: Optional[int] = Field(default=None, gt=0)
    axis_embeddings: AxisEmbeddingModel = Field(default_factory=AxisEmbeddingModel)
    processing_blocks: list[StructuredProcessingBlock] = Field(default_factory=list)
    image_cells: dict[str, str] = Field(default_factory=dict)
    image_encoder: "ImageEncoderConfig | None" = None
    image_frame_pooling: Literal["mean", "attention"] = "mean"

    @field_validator("axis_embeddings", mode="before")
    @classmethod
    @beartype
    def normalize_axis_embeddings(cls, v):
        if v is None:
            return {"type": "none", "axes": []}
        if isinstance(v, list):
            return {"type": "learned", "axes": v}
        return v

    @model_validator(mode="after")
    def validate_image_cells(self):
        if bool(self.image_cells) != (self.image_encoder is not None):
            raise ValueError(
                "structured image_cells and image_encoder must be set together"
            )
        return self


class ImageEncoderConfig(ConfigModel):
    lora_rank: StrictInt | None = Field(default=None, gt=0)
    lora_init_std: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    type: Literal["resnet", "pretrained", "frozen"] = "resnet"
    spatial_pool_size: int = Field(default=1, gt=0)
    depth: Literal[18, 34, 50, 101, 152] = 18
    block: Literal["basic", "bottleneck"] | None = None
    layers: tuple[int, int, int, int] | None = None
    model: Literal["resnet18", "resnet50"] = "resnet50"
    weights: str | None = None
    groups: int = Field(default=1, gt=0)
    width_per_group: int = Field(default=64, gt=0)
    replace_stride_with_dilation: tuple[bool, bool, bool] = (False, False, False)
    microbatch_size: int = Field(default=16, gt=0)

    @model_validator(mode="after")
    def validate_encoder(self):
        if self.lora_init_std is not None and self.lora_rank is None:
            raise ValueError("lora_init_std requires lora_rank")
        if self.lora_rank is not None and self.type != "pretrained":
            raise ValueError("lora_rank requires a pretrained image encoder")
        if self.type in {"pretrained", "frozen"}:
            allowed = {
                "resnet18": {"IMAGENET1K_V1"},
                "resnet50": {"IMAGENET1K_V1", "IMAGENET1K_V2"},
            }
            if self.weights not in allowed[self.model]:
                raise InputError(
                    f"{self.type.capitalize()} {self.model} requires an explicit weight version from "
                    f"{sorted(allowed[self.model])}"
                )
            if (
                (self.type == "frozen" and self.spatial_pool_size != 1)
                or self.block is not None
                or self.layers is not None
                or self.groups != 1
                or self.width_per_group != 64
                or any(self.replace_stride_with_dilation)
            ):
                raise ValueError(
                    f"{self.type.capitalize()} backbones use the published architecture unchanged"
                )
        elif self.weights is not None:
            raise ValueError(
                "Use type 'pretrained' to fine-tune published ResNet weights"
            )
        if (self.block is None) != (self.layers is None):
            raise ValueError("Custom ResNet requires both block and four stage depths")
        if self.layers is not None and any(depth <= 0 for depth in self.layers):
            raise ValueError("ResNet stage depths must be positive")
        basic = self.block == "basic" or (self.block is None and self.depth in {18, 34})
        if (
            self.type == "resnet"
            and basic
            and (
                self.groups != 1
                or self.width_per_group != 64
                or any(self.replace_stride_with_dilation)
            )
        ):
            raise ValueError(
                "Basic-block ResNet requires default groups, width, and strides"
            )
        return self


class ImageIngestionConfig(IngestionComponentBase):
    type: Literal["images"] = "images"
    views: list[str] = Field(..., min_length=1)
    output_dim: int = Field(..., gt=0)
    encoder: ImageEncoderConfig = Field(default_factory=ImageEncoderConfig)
    shared_encoder: str | None = Field(default=None, min_length=1)
    frame_pooling: Literal["mean", "attention"] = "mean"
    view_merge: Literal["mean", "concat"] = "concat"

    @field_validator("views")
    @classmethod
    def validate_views(cls, views):
        _validate_column_list_unique(views, "image views")
        return views


StructuredIngestionConfig.model_rebuild()


class LinearDecodingConfig(ConfigModel):
    """Project each support window directly to target outputs."""

    type: Literal["linear"] = "linear"
    target_columns: Optional[list[str]] = Field(default=None, min_length=1)

    @field_validator("target_columns")
    @classmethod
    @beartype
    def validate_target_columns(cls, v):
        if v is not None:
            _validate_column_list_unique(v, "linear decoding target_columns")
        return v


class MLPDecodingConfig(ConfigModel):
    """Flatten support windows and decode targets with a shared MLP branch."""

    type: Literal["mlp"]
    target_columns: Optional[list[str]] = Field(default=None, min_length=1)
    hidden_dims: list[int] = Field(..., min_length=1)
    activation: Literal["relu", "gelu", "silu"] = "relu"
    dropout: float = Field(0.0, ge=0.0, lt=1.0)
    hidden_weight_l2: float = Field(
        0.0,
        ge=0.0,
        allow_inf_nan=False,
    )

    @field_validator("target_columns")
    @classmethod
    @beartype
    def validate_target_columns(cls, v):
        if v is not None:
            _validate_column_list_unique(v, "mlp decoding target_columns")
        return v

    @field_validator("hidden_dims")
    @classmethod
    @beartype
    def validate_hidden_dims(cls, v):
        invalid_dims = [dim for dim in v if dim <= 0]
        if invalid_dims:
            raise ValueError(
                f"mlp decoding hidden_dims must be positive: {invalid_dims}"
            )
        return v


class AutoregressiveTransformerDecodingConfig(ConfigModel):
    """Decode ordered targets autoregressively within each temporal position."""

    type: Literal["autoregressive_transformer"]
    target_columns: list[str] = Field(min_length=1)
    architecture: "TransformerEncoderArchitectureConfig"
    generation_strategy: Literal["greedy"] = "greedy"
    shared_categorical_target_groups: list[list[str]] = Field(default_factory=list)
    tie_input_output_embeddings: bool = False

    @model_validator(mode="after")
    @beartype
    def validate_decoder(self):
        _validate_column_list_unique(
            self.target_columns,
            "autoregressive transformer decoding target_columns",
        )
        if self.architecture.position_encoding.type not in {"learned", "rope"}:
            raise ValueError(
                "autoregressive transformer decoding supports only learned and "
                "rope position encodings"
            )
        grouped: list[str] = []
        for index, group in enumerate(self.shared_categorical_target_groups):
            if len(group) < 2:
                raise ValueError(
                    "shared_categorical_target_groups entries must contain at least "
                    "two targets"
                )
            _validate_column_list_unique(
                group, f"shared_categorical_target_groups[{index}]"
            )
            unknown = set(group).difference(self.target_columns)
            if unknown:
                raise InputError(
                    "shared categorical groups reference targets outside "
                    f"target_columns: {brief(sorted(unknown))}"
                )
            grouped.extend(group)
        _validate_column_list_unique(grouped, "shared categorical target groups")
        return self


class ColumnDecoderConfig(ConfigModel):
    target_columns: list[str] | None = Field(default=None, min_length=1)

    @field_validator("target_columns")
    @classmethod
    def validate_columns(cls, columns):
        if columns is not None:
            _validate_column_list_unique(columns, "decoder target columns")
        return columns


class FeaturePoolDecodingConfig(ColumnDecoderConfig):
    type: Literal["feature_pool"]
    token_dim: int = Field(gt=0)


class SiameseDecodingConfig(ColumnDecoderConfig):
    type: Literal["siamese"]
    token_dim: int = Field(gt=0)


class GroupedDecodingConfig(ColumnDecoderConfig):
    type: Literal["grouped"]
    token_dim: int = Field(gt=0)
    groups: dict[str, list[str]] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_groups(self):
        columns = []
        for name, group in self.groups.items():
            validate_module_dict_key(name, "decoder group")
            if not group:
                raise ValueError("Decoder groups must contain targets")
            columns.extend(group)
        _validate_column_list_unique(columns, "decoder groups")
        if self.target_columns is None:
            self.target_columns = columns
        elif set(self.target_columns) != set(columns):
            raise ValueError("Decoder groups must partition target_columns")
        return self


class TemporalConvDecodingConfig(ColumnDecoderConfig):
    type: Literal["temporal_conv"]
    channels: int = Field(gt=0)
    kernel_size: int = Field(gt=0)
    dilation: int = Field(default=1, gt=0)


class StaticReadoutDecodingConfig(ColumnDecoderConfig):
    type: Literal["static_readout"]
    token_dim: int = Field(gt=0)


class DepthLayoutDecodingConfig(ColumnDecoderConfig):
    type: Literal["depth_layout"]
    layout: str
    architecture: "TransformerEncoderArchitectureConfig"

    @model_validator(mode="after")
    def validate_positions(self):
        if self.architecture.position_encoding.type not in {
            "learned",
            "sinusoidal",
            "rope",
        }:
            raise ValueError("Depth positions support learned, sinusoidal, and rope")
        return self


BranchDecodingConfig = Annotated[
    Union[
        LinearDecodingConfig,
        MLPDecodingConfig,
        FeaturePoolDecodingConfig,
        SiameseDecodingConfig,
        GroupedDecodingConfig,
        TemporalConvDecodingConfig,
        StaticReadoutDecodingConfig,
        DepthLayoutDecodingConfig,
        AutoregressiveTransformerDecodingConfig,
    ],
    Field(discriminator="type"),
]


DecodingSpecConfig = BranchDecodingConfig | dict[str, BranchDecodingConfig]


class DecoderComponentBase(ConfigModel):
    """Settings shared by every target-decoder component."""

    prediction_length: int = Field(..., gt=0)
    support_length: int = Field(1, gt=0)
    support_groups: Literal["aligned", "all"] = "aligned"
    initialization: ModelInitializationConfig = Field(
        default_factory=ModelInitializationConfig
    )

    @model_serializer(mode="wrap")
    def serialize_support(self, serializer):
        values = serializer(self)
        if self.support_groups == "aligned":
            values.pop("support_groups", None)
        return values


class LinearDecoderComponentConfig(DecoderComponentBase, LinearDecodingConfig):
    pass


class MLPDecoderComponentConfig(DecoderComponentBase, MLPDecodingConfig):
    pass


class AutoregressiveTransformerDecoderComponentConfig(
    DecoderComponentBase, AutoregressiveTransformerDecodingConfig
):
    pass


class FeaturePoolDecoderComponentConfig(
    DecoderComponentBase, FeaturePoolDecodingConfig
):
    pass


class SiameseDecoderComponentConfig(DecoderComponentBase, SiameseDecodingConfig):
    pass


class GroupedDecoderComponentConfig(DecoderComponentBase, GroupedDecodingConfig):
    pass


class TemporalConvDecoderComponentConfig(
    DecoderComponentBase, TemporalConvDecodingConfig
):
    pass


class StaticReadoutDecoderComponentConfig(
    DecoderComponentBase, StaticReadoutDecodingConfig
):
    pass


class DepthLayoutDecoderComponentConfig(
    DecoderComponentBase, DepthLayoutDecodingConfig
):
    pass


class JointTargetsConfig(DecoderComponentBase, ColumnDecoderConfig):
    """One parallel query per slot of real or categorical targets."""

    memory_prefix_tokens: int = Field(default=0, ge=0)

    type: Literal["joint_targets"]
    slots: list[list[str]] = Field(min_length=1)
    num_layers: int = Field(gt=0)
    num_heads: int = Field(gt=0)
    feedforward_dim: int = Field(gt=0)
    dropout: float = Field(default=0.0, ge=0, lt=1)

    @model_validator(mode="after")
    def validate_slots(self):
        fields = [name for slot in self.slots for name in slot]
        if not fields or any(len(slot) != len(self.slots[0]) for slot in self.slots):
            raise ValueError(
                "joint_targets slots must have the same nonzero target count"
            )
        _validate_column_list_unique(fields, "joint_targets slot fields")
        if self.target_columns is not None and set(fields) != set(self.target_columns):
            raise ValueError("joint_targets slots must cover the decoder targets")
        self.target_columns = fields
        return self


class CompositeDecoderComponentConfig(DecoderComponentBase):
    type: Literal["composite"]
    branches: dict[str, BranchDecodingConfig] = Field(..., min_length=1)

    @field_validator("branches")
    @classmethod
    @beartype
    def validate_branch_names(cls, branches):
        for branch_name in branches:
            validate_module_dict_key(
                branch_name, f"Target decoding branch {branch_name!r}"
            )
        return branches


DecoderComponentConfig = Annotated[
    Union[
        LinearDecoderComponentConfig,
        MLPDecoderComponentConfig,
        FeaturePoolDecoderComponentConfig,
        SiameseDecoderComponentConfig,
        GroupedDecoderComponentConfig,
        TemporalConvDecoderComponentConfig,
        StaticReadoutDecoderComponentConfig,
        DepthLayoutDecoderComponentConfig,
        AutoregressiveTransformerDecoderComponentConfig,
        JointTargetsConfig,
        CompositeDecoderComponentConfig,
    ],
    Field(discriminator="type"),
]


class BackboneAttentionConfig(ConfigModel):
    type: Literal["mha", "mqa", "gqa"] = "mha"
    num_heads: int = Field(..., gt=0)
    num_kv_heads: Optional[int] = Field(default=None, gt=0)
    output_projection: bool = True

    @model_validator(mode="after")
    @beartype
    def validate_heads(self):
        if self.num_kv_heads is None:
            if self.type == "gqa":
                raise ValueError("gqa requires num_kv_heads")
            self.num_kv_heads = 1 if self.type == "mqa" else self.num_heads
        if self.num_heads % self.num_kv_heads != 0:
            raise ValueError(
                f"num_heads {self.num_heads} must be divisible by num_kv_heads "
                f"{self.num_kv_heads}"
            )
        if self.type == "mha" and self.num_kv_heads != self.num_heads:
            raise ValueError("mha requires num_kv_heads to equal num_heads")
        if self.type == "mqa" and self.num_kv_heads != 1:
            raise ValueError("mqa requires num_kv_heads to equal 1")
        return self


class BackboneFeedForwardConfig(ConfigModel):
    hidden_dim: int = Field(..., gt=0)
    activation: Literal["relu", "gelu", "swiglu", "softplus"] = "swiglu"


class BackboneNormalizationConfig(ConfigModel):
    type: Literal["layer_norm", "rmsnorm"] = "rmsnorm"
    norm_first: bool = True


class BackbonePositionEncodingConfig(ConfigModel):
    type: Literal["learned", "rope", "range", "range_concat", "sinusoidal"] = "learned"
    theta: float = Field(default=10000.0, gt=0.0)


class TransformerEncoderArchitectureConfig(ConfigModel):
    """Capacity-independent transformer architecture shared by both encoders."""

    model_dim: int = Field(..., gt=0)
    num_layers: int = Field(..., gt=0)
    attention: BackboneAttentionConfig
    feed_forward: BackboneFeedForwardConfig
    normalization: BackboneNormalizationConfig = Field(
        default_factory=BackboneNormalizationConfig
    )
    position_encoding: BackbonePositionEncodingConfig = Field(
        default_factory=BackbonePositionEncodingConfig
    )
    dropout: float = Field(0.0, ge=0.0, lt=1.0)
    shared_layer_groups: list[list[int]] = Field(default_factory=list)

    @model_validator(mode="after")
    @beartype
    def validate_architecture(self):
        num_heads = self.attention.num_heads
        if self.model_dim % num_heads != 0:
            raise ValueError(
                f"model_dim {self.model_dim} must be divisible by num_heads {num_heads}"
            )
        if self.position_encoding.type == "rope":
            head_dim = self.model_dim // num_heads
            if head_dim % 2 != 0:
                raise ValueError(
                    f"RoPE requires an even head dimension, got {head_dim}"
                )
        seen_layers: set[int] = set()
        for group in self.shared_layer_groups:
            if len(group) < 2 or len(group) != len(set(group)):
                raise ValueError(
                    "shared_layer_groups entries must contain at least two unique "
                    "layer indices"
                )
            invalid = [i for i in group if i < 0 or i >= self.num_layers]
            if invalid:
                raise ValueError(
                    "shared_layer_groups references indices outside the backbone: "
                    f"{invalid}"
                )
            overlap = seen_layers & set(group)
            if overlap:
                raise InputError(
                    f"shared_layer_groups cannot overlap: {brief(sorted(overlap))}"
                )
            seen_layers.update(group)
        return self


DepthLayoutDecodingConfig.model_rebuild()
DepthLayoutDecoderComponentConfig.model_rebuild()
AutoregressiveTransformerDecodingConfig.model_rebuild()
AutoregressiveTransformerDecoderComponentConfig.model_rebuild()


class BackboneArchitectureConfig(TransformerEncoderArchitectureConfig):
    num_layers: int = Field(ge=0)
    max_context_length: int = Field(..., gt=0)
    position_encoding_scope: Literal["per_feature", "global"] = "per_feature"

    @model_validator(mode="before")
    @classmethod
    @beartype
    def default_global_position_scope(cls, values):
        if not isinstance(values, dict):
            return values
        position_encoding = values.get("position_encoding", {})
        position_type = (
            position_encoding.get("type", "learned")
            if isinstance(position_encoding, dict)
            else position_encoding.type
            if isinstance(position_encoding, BackbonePositionEncodingConfig)
            else "learned"
        )
        if (
            position_type in {"range", "range_concat", "sinusoidal"}
            and "position_encoding_scope" not in values
        ):
            values = dict(values)
            values["position_encoding_scope"] = "global"
        return values

    @model_validator(mode="after")
    def validate_temporal_positions(self):
        if (
            self.position_encoding.type in {"range", "range_concat", "sinusoidal"}
            and self.position_encoding_scope != "global"
        ):
            raise ValueError(
                f"position_encoding type {self.position_encoding.type!r} requires "
                "position_encoding_scope 'global'"
            )
        if self.position_encoding.type == "range_concat" and self.model_dim < 2:
            raise ValueError("range_concat requires model_dim to be at least 2")

        return self


class DepthTransformerIngestionConfig(IngestionComponentBase):
    type: Literal["depth_transformer"] = "depth_transformer"
    layout: str
    columns: list[str] = Field(min_length=1)
    output_dim: int = Field(gt=0)
    architecture: TransformerEncoderArchitectureConfig
    feature_embedding_dims: Optional[dict[str, int]] = None
    pooling: Literal["cls"] = "cls"

    @model_validator(mode="after")
    def validate_depth(self):
        _validate_column_list_unique(self.columns, "depth transformer columns")
        _validate_feature_embedding_dims(
            self.feature_embedding_dims, "depth feature widths"
        )
        if self.feature_embedding_dims is not None and set(
            self.feature_embedding_dims
        ) != set(self.columns):
            raise ValueError(
                "Depth feature widths must cover exactly the configured columns"
            )
        if self.architecture.position_encoding.type not in {
            "learned",
            "sinusoidal",
            "rope",
        }:
            raise ValueError("Depth positions support learned, sinusoidal, and rope")
        return self


class IngestionMergeConfig(ConfigModel):
    """How composite branch outputs are merged."""

    type: Literal["concat", "sum", "gated", "attention"] = "concat"
    softmax: Literal["standard", "max_excluding"] = "standard"

    @model_validator(mode="after")
    @beartype
    def validate_softmax(self):
        if self.softmax == "max_excluding" and self.type not in {"gated", "attention"}:
            raise ValueError(
                "merge.softmax='max_excluding' requires merge.type='gated' or 'attention'"
            )
        return self


class CompositeIngestionConfig(IngestionComponentBase):
    """Combine independently configured ingestion branches."""

    type: Literal["composite"]
    output_dim: Optional[int] = Field(default=None, gt=0)
    branches: dict[str, "IngestionComponentConfig"] = Field(..., min_length=1)
    merge: IngestionMergeConfig = Field(default_factory=IngestionMergeConfig)

    @field_validator("branches")
    @classmethod
    @beartype
    def validate_branch_names(cls, branches):
        for branch_name, branch in branches.items():
            if branch.type == "horizontal":
                raise ValueError(
                    "horizontal ingestion must be the root of an interface"
                )
            validate_module_dict_key(
                branch_name, f"Composite ingestion branch {branch_name!r}"
            )
        return branches


IngestionComponentConfig = Annotated[
    Union[
        EmbeddingIngestionConfig,
        HorizontalIngestionConfig,
        PassthroughIngestionConfig,
        FeaturePoolIngestionConfig,
        GroupedIngestionConfig,
        SiameseIngestionConfig,
        TemporalConvIngestionConfig,
        StructuredIngestionConfig,
        ImageIngestionConfig,
        DepthTransformerIngestionConfig,
        CompositeIngestionConfig,
    ],
    Field(discriminator="type"),
]


CompositeIngestionConfig.model_rebuild()
HorizontalIngestionConfig.model_rebuild()
BranchIngestionConfig = IngestionComponentConfig
IngestionSpecConfig = IngestionComponentConfig | dict[str, IngestionComponentConfig]


class BackboneRepositoryConfig(ConfigModel):
    backbone_id: Annotated[StrictStr, AfterValidator(directory_name)]
    load_policy: Literal["if_exists", "required"] = "if_exists"
    publish: bool = True
    conflict_policy: Literal["compare_and_swap"] = "compare_and_swap"


class BackboneComponentConfig(ConfigModel):
    initialization_seed: Optional[StrictInt] = Field(default=None, ge=0, le=2**63 - 1)
    architecture: BackboneArchitectureConfig
    repository: Optional[BackboneRepositoryConfig] = None
    initialization: ModelInitializationConfig = Field(
        default_factory=ModelInitializationConfig
    )

    @model_serializer(mode="wrap")
    def serialize_optional_seed(self, serializer):
        values = serializer(self)
        if self.initialization_seed is None:
            values.pop("initialization_seed", None)
        if values.get("type") == "composite" and values.get("output_dim") is None:
            values.pop("output_dim", None)
        return values


class ComponentSpec(ConfigModel):
    """A named component and its constructor arguments."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)


class ReplacementDistribution(ConfigModel):
    masked: float = Field(..., ge=0.0, le=1.0)
    random: float = Field(..., ge=0.0, le=1.0)
    identical: float = Field(..., ge=0.0, le=1.0)

    @model_validator(mode="after")
    @beartype
    def validate_sum(self):
        total = self.masked + self.random + self.identical
        if not math.isclose(total, 1.0, abs_tol=1e-5):
            raise ValueError(
                f"Replacement distribution probabilities must sum to 1.0, got {total}"
            )
        return self


class BERTSpecModel(ConfigModel):
    evaluation_mask_seed: SeedInteger | Literal["run"] = 0
    masking_probability: float = Field(..., gt=0.0, le=1.0)
    replacement_distribution: ReplacementDistribution
    span_masking: ProbabilityDistribution


class NextOccurrenceConfigModel(ConfigModel):
    column_name: str
    target_values: list[NextOccurrenceTargetValue] = Field(..., min_length=1)


class ResumeConfig(ConfigModel):
    """Policy for resuming the same run from its complete checkpoint."""

    policy: Literal["never", "if_exists", "required"] = "if_exists"
    checkpoint_path: Optional[str] = None
    mode: Literal["exact", "reset_environments"] = "exact"

    @model_validator(mode="after")
    @beartype
    def validate_checkpoint_path(self):
        if self.policy == "required" and not self.checkpoint_path:
            raise ValueError(
                "run.recovery.resume.checkpoint_path is required when "
                "policy is 'required'"
            )
        if (
            self.checkpoint_path is not None
            and not self.checkpoint_path.lower().endswith(".pt")
        ):
            raise ValueError("run.recovery.resume.checkpoint_path must name a .pt file")
        return self
