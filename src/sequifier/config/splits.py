"""Named preprocessing partitions in temporal order."""

from datetime import date, datetime
from typing import Literal

import numpy as np
from pydantic import Field, StrictInt, field_validator, model_validator

from sequifier.config.identifiers import identifier
from sequifier.config.naming import ConfigModel
from sequifier.diagnostics import InputError, brief


class WindowSplit(ConfigModel):
    window_length: StrictInt = Field(gt=0)
    fraction: float | None = Field(default=None, gt=0, le=1, allow_inf_nan=False)
    cutoff: int | str | date | datetime | None = None
    prediction_aligned: bool = False


class WindowStrideSettings(ConfigModel):
    window_stride: int | None = Field(default=None, gt=0)

    split_method: Literal["between_sequence", "within_sequence", "value_cutoff"] = (
        "between_sequence"
    )
    split_column: str | None = None
    splits: dict[str, WindowSplit] = Field(min_length=1)
    max_target_offset: int = Field(default=1, ge=0)
    prediction_length: int | None = Field(default=None, gt=0)
    prediction_alignment_steps: int = Field(default=1, gt=0)
    target_offset: int | None = Field(default=None, ge=0)

    @property
    def window_lengths(self):
        return [split.window_length for split in self.splits.values()]

    @property
    def prediction_aligned_splits(self):
        return [
            index
            for index, split in enumerate(self.splits.values())
            if split.prediction_aligned
        ]

    @property
    def resolved_window_stride(self) -> int:
        return (
            self.window_lengths[0] if self.window_stride is None else self.window_stride
        )

    def validate_window_placement(self):
        widths = self.window_lengths
        if any(width <= self.max_target_offset for width in widths):
            raise ValueError("Each split window_length must exceed max_target_offset")
        if any(
            width != widths[0] + self.prediction_alignment_steps - 1
            for width in widths[2:]
        ):
            raise ValueError(
                "All splits after the first two must have window_length equal to "
                "the training width + (prediction_alignment_steps - 1)"
            )
        aligned = self.prediction_aligned_splits
        if aligned:
            if self.prediction_length is None or self.target_offset is None:
                raise ValueError(
                    "An aligned split requires prediction_length and target_offset"
                )
            if self.target_offset != self.max_target_offset:
                raise ValueError(
                    "Aligned placement requires target_offset == max_target_offset"
                )
            if any(
                self.prediction_alignment_steps * self.prediction_length
                > widths[i] - self.max_target_offset
                for i in aligned
            ):
                raise ValueError(
                    "Aligned window width cannot hold all prediction steps "
                    "after max_target_offset"
                )
        elif self.prediction_length is not None or self.target_offset is not None:
            raise ValueError(
                "prediction_length and target_offset require at least one aligned split"
            )

    @property
    def split_ratios(self):
        if self.split_method == "value_cutoff":
            return None
        return [
            split.fraction
            for split in self.splits.values()
            if split.fraction is not None
        ]

    @property
    def split_values(self):
        if self.split_method != "value_cutoff":
            return None
        return [split.cutoff for split in list(self.splits.values())[:-1]]

    def window_metadata(self):
        return {
            "window_length": self.window_lengths[0],
            "window_lengths": self.window_lengths,
            "window_stride": self.resolved_window_stride,
            "max_target_offset": self.max_target_offset,
            "prediction_length": self.prediction_length,
            "target_offset": self.target_offset,
            "prediction_aligned_splits": self.prediction_aligned_splits,
            "prediction_alignment_steps": self.prediction_alignment_steps,
        }

    def split_metadata(self):
        cutoffs = self.split_values
        return {
            "split_names": list(self.splits),
            "split_ratios": self.split_ratios,
            "split_method": self.split_method,
            "split_column": self.split_column,
            "split_values": [
                value.isoformat() if isinstance(value, date) else value
                for value in cutoffs
            ]
            if cutoffs is not None
            else None,
        }

    def validate_split_method(self):
        for name in self.splits:
            identifier(name, "Split")
        if next(iter(self.splits)) != "train":
            raise ValueError("The first split must be train (used for feature fitting)")
        entries = list(self.splits.values())
        if self.split_method == "value_cutoff":
            if (
                any(s.fraction is not None for s in entries)
                or any(s.cutoff is None for s in entries[:-1])
                or entries[-1].cutoff is not None
            ):
                raise ValueError(
                    "Cutoff partitions require a cutoff on every split except the last, and no fractions"
                )
        elif any(
            s.cutoff is not None or s.fraction is None for s in entries
        ) or not np.isclose(
            sum(s.fraction for s in entries if s.fraction is not None),
            1.0,
        ):
            raise ValueError(
                "Ratio partitions require fractions summing to one and no cutoffs"
            )
        if self.split_method == "value_cutoff":
            if not self.split_column:
                raise ValueError(
                    "split_column must be set when split_method is 'value_cutoff'"
                )
            if len(entries) < 2:
                raise ValueError("A cutoff partition requires at least two splits")
            if self.split_column in {"sequenceId", "itemPosition"}:
                raise ValueError("split_column cannot be sequenceId or itemPosition")
            if self.split_column == "__sequifier_split_value":
                raise ValueError(
                    "split_column cannot use reserved name '__sequifier_split_value'"
                )
        elif self.split_column is not None:
            raise ValueError(
                "split_column is only valid when split_method is 'value_cutoff'"
            )


def validate_preprocessing_columns(config, *, mask_column):
    from sequifier.config.column_names import validate_column_names
    from sequifier.io.sample_order import curriculum_columns

    for field in (
        "selected_columns",
        "column_data_types",
        "categorical_columns",
        "real_columns",
        "static_categorical_columns",
        "static_real_columns",
        "cardinality_config",
        "use_precomputed_maps",
    ):
        validate_column_names(getattr(config, field) or (), field)
    for field, name in (
        ("split_column", config.split_column),
        ("time_alignment_column", config.time_alignment_column),
        ("mask_column", mask_column),
    ):
        if name is not None:
            if not name:
                raise ValueError(f"{field} cannot be empty")
            validate_column_names([name], field)
    if config.split_column and config.split_column == mask_column:
        raise ValueError("split_column cannot also be mask_column")
    static = config.static_categorical_columns + config.static_real_columns
    if "" in static or len(static) != len(set(static)):
        raise ValueError("Static column roles must be disjoint, unique and non-empty")

    reserved = {
        "",
        "sequenceId",
        "itemPosition",
        mask_column,
        config.split_column,
        *(layout.position_column for _, layout in config.depth_layouts.items()),
        *config.depth_layouts.deep_columns,
    }
    curriculum = curriculum_columns(config.curriculum_column)
    validate_column_names(curriculum, "curriculum_column")
    if config.curriculum_column is not None and (
        not curriculum
        or len(set(curriculum)) != len(curriculum)
        or reserved.intersection(curriculum)
    ):
        raise ValueError("curriculum_column must name distinct auxiliary columns")

    names = config.indexed_passthrough
    validate_column_names(names, "indexed_passthrough", allowed=("__collection",))
    reserved.update((*curriculum, config.time_alignment_column))
    if len(set(names)) != len(names) or reserved.intersection(names):
        raise ValueError("Indexed passthrough must name distinct auxiliary columns")
    if conflicts := set(names).intersection(config.selected_columns or ()):
        raise InputError(
            f"Columns cannot be selected features and passthrough: {brief(sorted(conflicts))}"
        )


def validate_disjoint_roles(categorical, real):
    if overlap := set(categorical) & set(real):
        raise InputError(
            f"Columns cannot be both categorical and real: {brief(sorted(overlap))}"
        )


class SequencePreprocessingSettings(WindowStrideSettings):
    categorical_columns: list[str] | None = None
    real_columns: list[str] | None = None
    metadata_config_path: str | None = None
    normalize_real_columns: bool = True

    @property
    def inherits_normalization(self) -> bool:
        return bool(self.metadata_config_path) and (
            "normalize_real_columns" not in self.model_fields_set
        )

    def resolve_normalization(self, fitted: bool) -> bool:
        return fitted if self.inherits_normalization else self.normalize_real_columns

    @field_validator("categorical_columns", "real_columns")
    @classmethod
    def validate_role_names(cls, names, info):
        if names is not None and (not all(names) or len(names) != len(set(names))):
            raise ValueError(f"{info.field_name} must contain unique, non-empty names")
        return names

    @model_validator(mode="after")
    def validate_roles(self):
        validate_disjoint_roles(self.categorical_columns or (), self.real_columns or ())
        return self
