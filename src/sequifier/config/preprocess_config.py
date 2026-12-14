import os
import warnings
from pathlib import Path
from typing import Any, Literal, Optional, Union

from pydantic import ConfigDict, Field, PrivateAttr, field_validator, model_validator

from sequifier.config.cardinality import (
    CardinalityHashingModel as CardinalityHashingModel,
)
from sequifier.config.cardinality import CardinalityLimitModel
from sequifier.config.column_names import validate_column_names
from sequifier.config.command_ownership import (
    CommandRunSettings,
    PreprocessingRunSettings,
    bind_request_seed,
)
from sequifier.config.composition import (
    load_composed_yaml_config,
    merge_config_fragments,
)
from sequifier.config.depth_layout import DepthLayoutRegistryModel
from sequifier.config.image_config import ImageSourceConfig, PreconditioningImageConfig
from sequifier.config.naming import ConfigModel
from sequifier.config.sequence_import_config import (
    PreparePolicyConfig,
    SequenceImportConfig,
    select_policy_input,
)
from sequifier.config.splits import SequencePreprocessingSettings
from sequifier.config.splits import WindowSplit as WindowSplit
from sequifier.helpers import try_catch_excess_keys
from sequifier.typechecking import beartype


def preprocessing_request(config_path, args_config, *, input_paths=None):
    config_values = load_composed_yaml_config(config_path, input_paths=input_paths)

    from sequifier.config.command_ownership import apply_run_overrides

    config_values, args_config = apply_run_overrides(config_values, args_config)
    config_values = merge_config_fragments((config_values, args_config))

    if (
        config_values.get("operation") in ("import_sequences", "prepare_policy")
        and "preprocessing_data_path" in args_config
    ):
        # Keep the authored folder itself. The resolver discovers its current members.
        source = config_values.setdefault("source", {})
        for key in ("paths", "split", "manifest_path"):
            source.pop(key, None)
    return config_values


def load_preprocessor_config(config_path, args_config):
    return resolve_preprocessing_request(
        preprocessing_request(config_path, args_config), config_path
    )


def rollout_preprocessing_config(
    config_path, manifest, directory, root, seed, config_files
):
    """Bind a preprocessing recipe to committed sequences and its destination."""
    values = load_composed_yaml_config(str(config_path), input_paths=config_files)
    values = bind_request_seed(values, seed)
    values.setdefault("run", {})["project_root"] = str(root)
    values["read_format"] = "sequence"
    if values.get("operation") == "prepare_policy":
        values["output_path"] = str(directory)
        select_policy_input(values, manifest, source_format="sequifier.sequence-data")
        return PreparePolicyConfig.model_validate(values)
    values.update(
        storage="indexed",
        output_path=str(directory),
        preprocessing_data_path=str(manifest),
    )
    return PreprocessorModel.model_validate(values)


def resolve_preprocessing_request(config_values, config_path):
    operation = config_values.get("operation")
    if operation in ("import_sequences", "prepare_policy"):
        if operation == "import_sequences":
            if "preprocessing_data_path" in config_values:
                from copy import deepcopy

                config_values = deepcopy(config_values)
                select_policy_input(
                    config_values, config_values["preprocessing_data_path"]
                )
            return SequenceImportConfig.model_validate(config_values)
        return try_catch_excess_keys(config_path, PreparePolicyConfig, config_values)
    if config_values.get("operation") == "export_metadata":
        return try_catch_excess_keys(config_path, ExportMetadataConfig, config_values)
    if config_values.get("operation") == "prepare_inference":
        return try_catch_excess_keys(config_path, PrepareInferenceConfig, config_values)
    return try_catch_excess_keys(
        config_path,
        PreprocessorModel,
        config_values,
    )


class ExportMetadataConfig(ConfigModel):
    operation: Literal["export_metadata"]
    run: CommandRunSettings = Field(default_factory=CommandRunSettings)
    model_path: str
    model_interface: str | None = None
    output_path: str


class PrepareInferenceConfig(ConfigModel):
    _published_directory: Path | None = PrivateAttr(default=None)

    operation: Literal["prepare_inference"]
    run: PreprocessingRunSettings = Field(default_factory=PreprocessingRunSettings)
    preprocessing_data_path: str
    metadata_config_path: str | None = None
    model_path: str | None = None
    model_interface: str | None = None
    output_path: str
    read_format: Literal["csv", "parquet", "sequence"] | None = None
    static_data_path: str | None = None
    passthrough_columns: list[str] = Field(default_factory=list)
    image_paths: dict[str, str] = Field(default_factory=dict)
    preconditioning_image_paths: dict[str, str] | None = None
    mask_column: str | None = None

    @model_validator(mode="after")
    def validate_column_roles(self):
        if bool(self.model_path) == bool(self.metadata_config_path):
            raise ValueError(
                "Provide exactly one of metadata_config_path and model_path"
            )
        if self.model_interface and not self.model_path:
            raise ValueError("model_interface requires model_path")
        validate_column_names(
            self.passthrough_columns,
            "passthrough_columns",
            allowed=("__collection",),
        )
        if self.mask_column:
            validate_column_names([self.mask_column], "mask_column")
        return self


class PreprocessorModel(SequencePreprocessingSettings):
    """Top-level preprocessing config."""

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    _published_directory: Path | None = PrivateAttr(default=None)

    depth_layouts: DepthLayoutRegistryModel = Field(
        default_factory=DepthLayoutRegistryModel
    )
    run: PreprocessingRunSettings = Field(default_factory=PreprocessingRunSettings)
    preprocessing_data_path: str
    static_data_path: Optional[str] = None
    image_sources: dict[str, ImageSourceConfig] = Field(default_factory=dict)
    time_alignment_column: str | None = None
    preconditioning_image: PreconditioningImageConfig | None = None
    static_categorical_columns: list[str] = Field(default_factory=list)
    static_real_columns: list[str] = Field(default_factory=list)

    read_format: str = "csv"
    write_format: str = "parquet"
    output_path: str | None = Field(default=None, min_length=1)
    storage: Literal["windows", "indexed"] = "windows"
    embed_media: bool = False
    indexed_passthrough: list[str] = Field(default_factory=list)
    merge_output: bool = True
    allow_sequence_splitting: bool = False
    selected_columns: Optional[list[str]] = None
    column_data_types: Optional[dict[str, str]] = None
    normalize_real_columns: bool = True
    normalize_on_all_data: bool = False

    max_rows: Optional[int] = None
    batches_per_file: int = 1024
    process_by_file: bool = True

    use_precomputed_maps: Optional[list[str]] = None
    cardinality_config: dict[str, CardinalityLimitModel] = Field(default_factory=dict)
    metadata_config_path: Optional[str] = None
    mask_column: Optional[str] = None
    curriculum_column: Optional[Union[str, list[str]]] = None

    @property
    def project_root(self):
        return self.run.project_root

    @property
    def seed(self):
        return self.run.reproducibility.seed

    @property
    def num_workers(self):
        return self.run.execution.data_loading.num_workers

    @model_validator(mode="after")
    def validate_resources(self):
        from sequifier.io.sample_order import curriculum_columns

        for field in (
            "selected_columns",
            "column_data_types",
            "categorical_columns",
            "real_columns",
            "cardinality_config",
            "use_precomputed_maps",
            "static_categorical_columns",
            "static_real_columns",
        ):
            validate_column_names(getattr(self, field) or (), field)
        validate_column_names(
            self.indexed_passthrough,
            "indexed_passthrough",
            allowed=("__collection",),
        )
        for field in ("split_column", "time_alignment_column", "mask_column"):
            if name := getattr(self, field):
                validate_column_names(
                    [name],
                    field,
                )
        validate_column_names(
            curriculum_columns(self.curriculum_column), "curriculum_column"
        )
        if self.storage == "indexed" and not self.output_path:
            raise ValueError("Indexed preprocessing requires output_path")
        if self.storage == "windows" and (self.embed_media or self.indexed_passthrough):
            raise ValueError(
                "embed_media and indexed_passthrough require indexed storage"
            )
        passthrough = set(self.indexed_passthrough)
        reserved = {
            "",
            "sequenceId",
            "itemPosition",
            self.mask_column,
            self.split_column,
            self.time_alignment_column,
            *curriculum_columns(self.curriculum_column),
            *(layout.position_column for _, layout in self.depth_layouts.items()),
            *self.depth_layouts.deep_columns,
        }
        if len(passthrough) != len(self.indexed_passthrough) or reserved & passthrough:
            raise ValueError("Indexed passthrough must name distinct auxiliary columns")
        if conflicts := passthrough.intersection(self.selected_columns or ()):
            raise ValueError(
                f"Columns cannot be selected features and passthrough: {sorted(conflicts)}"
            )
        return self

    @field_validator("image_sources")
    @classmethod
    def validate_image_source_names(cls, sources):
        if any(not name.isidentifier() for name in sources):
            raise ValueError("Image view names must be identifiers")
        return sources

    @field_validator("time_alignment_column")
    @classmethod
    def validate_time_alignment_column(cls, column):
        if column in {"sequenceId", "itemPosition"}:
            raise ValueError("time_alignment_column must name a separate input column")
        return column

    @model_validator(mode="after")
    def validate_static_source(self):
        if self.static_data_path is None:
            if (self.static_categorical_columns or self.static_real_columns) and not (
                self.read_format == "sequence"
                or self.preprocessing_data_path.lower().endswith(".json")
            ):
                raise ValueError("Static column roles require static_data_path")
            return self
        path = self.static_data_path
        if not os.path.isfile(path) or not path.lower().endswith((".csv", ".parquet")):
            raise ValueError(
                "static_data_path must name an existing CSV or Parquet file"
            )
        if set(self.static_categorical_columns) & set(self.static_real_columns):
            raise ValueError("Static categorical and real columns must be disjoint")
        if len(self.static_categorical_columns) != len(
            set(self.static_categorical_columns)
        ) or len(self.static_real_columns) != len(set(self.static_real_columns)):
            raise ValueError("Static column roles must not contain duplicates")
        if any(
            not name or name == "sequenceId"
            for name in self.static_categorical_columns + self.static_real_columns
        ):
            raise ValueError(
                "Static column roles cannot name sequenceId or an empty column"
            )
        return self

    @field_validator("curriculum_column")
    @classmethod
    def validate_curriculum_columns(cls, value):
        columns = [value] if isinstance(value, str) else value
        if columns is not None and (
            not columns
            or any(not column for column in columns)
            or any(
                column.startswith("__sequifier_curriculum_value_") for column in columns
            )
            or len(columns) != len(set(columns))
        ):
            raise ValueError("curriculum_column must contain unique, non-empty names")
        return value

    @field_validator("preprocessing_data_path", "static_data_path", mode="before")
    @classmethod
    def resolve_input_path(cls, value, info):
        run = info.data.get("run")
        if value is not None and run is not None and run.project_root != ".":
            from sequifier.helpers import normalize_path

            return os.path.abspath(normalize_path(str(value), run.project_root))
        return value

    @field_validator("read_format")
    @classmethod
    @beartype
    def validate_read_format(cls, v: str) -> str:
        supported_formats = ["csv", "parquet", "sequence"]
        if v not in supported_formats:
            raise ValueError(
                f"Currently only {', '.join(supported_formats)} are supported "
                "for preprocessing input"
            )
        return v

    @field_validator("write_format")
    @classmethod
    @beartype
    def validate_write_format(cls, v: str) -> str:
        supported_formats = ["csv", "parquet", "pt"]
        if v not in supported_formats:
            raise ValueError(
                f"Currently only {', '.join(supported_formats)} are supported "
                "for preprocessing output"
            )
        return v

    @field_validator("merge_output")
    @classmethod
    @beartype
    def validate_format2(cls, v: bool, info: Any):
        if info.data.get("storage") == "indexed":
            return v
        write_format = info.data.get("write_format")

        if write_format == "pt" and v is True:
            raise ValueError(
                "With write_format 'pt', merge_output must be set to False"
            )

        if (
            write_format == "parquet"
            and v is True
            and info.data.get("storage") != "indexed"
        ):
            warnings.warn(
                "Training on distributed data in parquet format takes significantly more CPU per GPU than with 'pt'. Inferring on distributed data in parquet is less efficient than with 'pt'"
            )

        # Allow "parquet" to have merge_output = False
        if write_format not in ["pt", "parquet"] and v is False:
            raise ValueError(
                f"With write_format '{write_format}', merge_output must be set to True. "
                "Only 'pt' and 'parquet' formats support uncombined (split) output."
            )

        return v

    @model_validator(mode="after")
    def validate_output_format(self):
        # Field validators do not run for an omitted, defaulted merge_output.
        if (
            self.storage != "indexed"
            and self.write_format == "pt"
            and self.merge_output
        ):
            raise ValueError(
                "With write_format 'pt', merge_output must be set to False"
            )
        return self

    @field_validator("batches_per_file")
    @classmethod
    @beartype
    def validate_batches_per_file(cls, v: int) -> int:
        if v < 1:
            raise ValueError("batches_per_file must be a positive integer")
        return v

    @field_validator("column_data_types")
    @classmethod
    @beartype
    def validate_column_types(
        cls, v: Optional[dict[str, str]], info: Any
    ) -> Optional[dict[str, str]]:
        from sequifier.config.column_names import normalize_column_dtypes

        return normalize_column_dtypes(
            v,
            temporal_columns=(
                info.data.get("split_column"),
                info.data.get("time_alignment_column"),
            ),
        )

    @model_validator(mode="after")
    @beartype
    def validate_preprocessing_settings(self) -> "PreprocessorModel":
        categorical = set(self.categorical_columns or [])
        real = set(self.real_columns or [])
        declared = categorical | real
        from sequifier.config.column_names import validate_feature_rules

        validate_feature_rules(
            self.categorical_columns,
            self.real_columns,
            self.static_categorical_columns,
            self.static_real_columns,
            self.column_data_types,
            self.cardinality_config,
            self.use_precomputed_maps,
        )
        temporal_limits = set(self.cardinality_config) - set(
            self.static_categorical_columns
        )
        if self.selected_columns is not None:
            unselected_cardinality = temporal_limits - set(self.selected_columns)
            if unselected_cardinality:
                raise ValueError(
                    "cardinality_config columns must be selected columns. "
                    f"Not selected: {sorted(unselected_cardinality)}"
                )
        if self.selected_columns is not None:
            unknown = declared - set(self.selected_columns)
            if unknown:
                raise ValueError(
                    "categorical_columns and real_columns must be selected columns. "
                    f"Not selected: {sorted(unknown)}"
                )

        self.validate_split_method()
        if self.split_method == "value_cutoff":
            if self.split_column == self.mask_column:
                raise ValueError("split_column cannot also be mask_column")
            curriculum_columns = (
                [self.curriculum_column]
                if isinstance(self.curriculum_column, str)
                else self.curriculum_column or []
            )
            if self.split_column in curriculum_columns:
                raise ValueError("split_column cannot also be a curriculum_column")
            temporal_columns = {
                column
                for column, dtype in (self.column_data_types or {}).items()
                if dtype.startswith(("Date", "Datetime"))
            }
            if temporal_columns - {self.split_column, self.time_alignment_column}:
                raise ValueError(
                    "Only split_column or time_alignment_column may have a timestamp column_data_type"
                )
        elif any(
            column != self.time_alignment_column
            and dtype.startswith(("Date", "Datetime"))
            for column, dtype in (self.column_data_types or {}).items()
        ):
            raise ValueError(
                "Timestamp columns require time_alignment_column or value_cutoff split_column"
            )
        if self.depth_layouts:
            if self.split_method == "value_cutoff":
                raise ValueError(
                    "value_cutoff splitting is not supported with depth_layouts"
                )
            if self.mask_column is not None or (
                self.storage != "indexed"
                and (self.write_format != "pt" or self.merge_output)
            ):
                raise ValueError(
                    "Depth preprocessing requires write_format: pt, merge_output: false, and no mask_column"
                )
            if len(self.depth_layouts.root) != 1:
                raise ValueError("Raw preprocessing currently accepts one depth layout")
            if self.selected_columns is not None and not set(
                self.depth_layouts.deep_columns
            ) <= set(self.selected_columns):
                raise ValueError("selected_columns must include every depth feature")
            positions = {
                layout.position_column for _, layout in self.depth_layouts.items()
            }
            if positions.intersection(
                self.selected_columns or []
            ) or positions.intersection(self.column_data_types or {}):
                raise ValueError(
                    "Depth position columns are coordinates, not selected features or column_data_types"
                )
        if self.mask_column in ("sequenceId", "itemPosition"):
            raise ValueError("mask_column cannot be sequenceId or itemPosition")
        curriculum_columns = (
            [self.curriculum_column]
            if isinstance(self.curriculum_column, str)
            else self.curriculum_column or []
        )
        if set(curriculum_columns) & {"sequenceId", "itemPosition"}:
            raise ValueError("curriculum_column cannot be sequenceId or itemPosition")
        if curriculum_columns and (
            self.mask_column in curriculum_columns
            or set(curriculum_columns)
            & {layout.position_column for _, layout in self.depth_layouts.items()}
            or set(curriculum_columns) & set(self.depth_layouts.deep_columns)
        ):
            raise ValueError(
                "curriculum_column cannot also be a mask or depth feature/position "
                "column"
            )
        self.validate_window_placement()
        if self.prediction_aligned_splits and self.allow_sequence_splitting:
            raise ValueError(
                "Aligned placement requires allow_sequence_splitting: false"
            )
        return self
