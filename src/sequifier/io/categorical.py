"""Shared categorical lookup rules for preprocessing and policy histories."""

import math

import numpy as np
import polars as pl

from sequifier.special_tokens import SPECIAL_TOKEN_IDS, SPECIAL_TOKEN_LABELS

HASH_BUCKET_LABEL_PREFIX = "[hash_bucket:"
_MASK = (1 << 64) - 1


def categorical_label_type(dtype):
    if isinstance(dtype, (pl.List, pl.Array)):
        dtype = dtype.inner
    name = str(dtype).lower()
    if name == "boolean":
        return "bool"
    if name.startswith(("int", "uint")):
        return "int"
    if name.startswith("float"):
        return "float"
    return "str"


def is_hash_bucket_label(value):
    return (
        isinstance(value, str)
        and value.startswith(HASH_BUCKET_LABEL_PREFIX)
        and value.endswith("]")
    )


def _typed_label(key, label_type, hashing):
    if (
        not label_type
        or key in SPECIAL_TOKEN_LABELS
        or (hashing and is_hash_bucket_label(key))
    ):
        return key
    if label_type == "bool":
        number = int(key)
        if number not in (0, 1):
            raise ValueError
        return bool(number)
    if label_type == "float":
        number = float(key)
        if not math.isfinite(number):
            raise ValueError
        return number
    if label_type == "int":
        return int(key)
    return str(key)


def category_maps(entries, label_type=None, hashing=True, *, column):
    """Build both directions together, before JSON or type conversion can merge keys."""
    ids = {}
    labels: dict[int, str | int | float] = {**SPECIAL_TOKEN_IDS.labels_by_id}
    error = f"{column or 'Categorical feature'}: categorical map is not invertible"
    for key, code in entries:
        if isinstance(code, float) and code.is_integer():
            code = int(code)
        if not isinstance(code, int) or isinstance(code, bool) or code < 0:
            raise ValueError(
                f"{error}. ID for {key!r} must be a nonnegative integer, got {code!r}"
            )
        try:
            label = _typed_label(key, label_type, hashing)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                f"{error}. Invalid {label_type} category label {key!r}"
            ) from exc
        if label in ids:
            raise ValueError(
                f"{error}. IDs {ids[label]} and {code} have duplicate "
                f"{label_type or 'category'} label {label!r}"
            )
        if label in SPECIAL_TOKEN_LABELS and labels.get(code) != label:
            raise ValueError(f"{error}. Reserved label {label!r} cannot use ID {code}")
        if code in labels and labels[code] != label:
            raise ValueError(
                f"{error}. ID {code} maps to both {labels[code]!r} and {label!r}"
            )
        ids[label] = code
        labels[code] = label
    return ids, labels


def inverse_id_map(mapping, label_type, hashing=True, *, column=None):
    """Decode fitted labels, including the canonical reserved IDs."""
    _, labels = category_maps(mapping.items(), label_type, hashing, column=column)
    return labels


def validate_category_values(column: pl.Series, *, hashing: bool) -> None:
    if column.dtype not in (pl.String, pl.Categorical):
        return
    values = column.drop_nulls()
    mask = SPECIAL_TOKEN_IDS.labels_by_id[SPECIAL_TOKEN_IDS.mask]
    if values.eq(mask).any():
        raise ValueError(f"Found value {mask!r} in {column.name}, this is invalid")
    if hashing and any(is_hash_bucket_label(value) for value in values.to_list()):
        raise ValueError(
            f"Values beginning with {HASH_BUCKET_LABEL_PREFIX!r} are reserved for hashing buckets in {column.name}"
        )


def _stable_category_hash(value, seed):
    if isinstance(value, (bool, np.bool_)):
        payload = b"b:1" if value else b"b:0"
    elif isinstance(value, (int, np.integer)):
        payload = f"i:{int(value)}".encode("ascii")
    elif isinstance(value, str):
        payload = b"s:" + value.encode("utf-8")
    else:
        raise TypeError("Categorical hashing requires a string, boolean, or integer")
    result = 14695981039346656037 ^ (seed & _MASK)
    for byte in payload:
        result = ((result ^ byte) * 1099511628211) & _MASK
    return result


class CategoricalCodec:
    mapping: dict[str | int | float, int]

    def __init__(
        self, mapping, dtype, cardinality=None, *, column=None, label_type=None
    ):
        source_type = categorical_label_type(dtype)
        self.column = column
        self.cast = None
        if label_type and dtype != pl.Null and source_type != label_type:
            if {source_type, label_type} != {"int", "float"}:
                raise ValueError(
                    f"{column}: expected fitted {label_type} category labels, got {dtype}"
                )
            self.cast = pl.Int64 if label_type == "int" else pl.Float64
        label_type = label_type or source_type
        self.other = SPECIAL_TOKEN_IDS.other
        self.cardinality = bool(cardinality)
        self.missing = SPECIAL_TOKEN_IDS.unknown if cardinality else self.other
        self.hashing = (cardinality or {}).get("hashing")
        mapping, _ = category_maps(
            mapping.items(), label_type, bool(self.hashing), column=column
        )
        if self.hashing:
            buckets = {k: v for k, v in mapping.items() if is_hash_bucket_label(k)}
            self.bucket_count = int(self.hashing["num_buckets"])
            if not buckets or len(buckets) != self.bucket_count:
                raise ValueError(
                    "Categorical map does not contain the configured hash buckets"
                )
            self.bucket_start = min(buckets.values())
            self.buckets = buckets
            self.seed = int(self.hashing.get("seed", 0))
        self.mapping = {
            key: value
            for key, value in mapping.items()
            if not (self.hashing and is_hash_bucket_label(key))
            and not (cardinality and key == "[mask]")
            and (label_type == "str" or key not in SPECIAL_TOKEN_LABELS)
        }
        if label_type == "str" and cardinality:
            self.mapping.update({"[unknown]": self.missing, "[other]": self.other})

    def _numeric_label(self, value):
        if self.cast == pl.Int64:
            if not value.is_integer():
                raise ValueError(
                    f"{self.column}: categorical numeric labels must be integers"
                )
            return int(value)
        if float(value) != value:
            raise ValueError(f"{self.column}: imprecise floating-point label {value}")
        return float(value)

    def encode(self, value):
        if value is None:
            return self.missing
        if self.cast is not None:
            value = self._numeric_label(value)
        if self.cardinality and value == "[mask]":
            raise ValueError("Reserved categorical value '[mask]'")
        if value in self.mapping:
            return self.mapping[value]
        if self.hashing:
            if value in self.buckets:
                return self.buckets[value]
            return (
                self.bucket_start
                + _stable_category_hash(value, self.seed) % self.bucket_count
            )
        return self.other

    def expression(self, name):
        source = pl.col(name)
        if self.cast is not None:
            source = source.map_elements(self._numeric_label, return_dtype=self.cast)
        fallback = pl.lit(self.other, dtype=pl.Int64)
        if self.hashing:
            hashes = source.map_elements(
                lambda value: _stable_category_hash(value, self.seed),
                return_dtype=pl.UInt64,
            )
            fallback = (
                pl.lit(self.bucket_start, dtype=pl.UInt64)
                + hashes % pl.lit(self.bucket_count, dtype=pl.UInt64)
            ).cast(pl.Int64)
        if self.mapping:
            fallback = source.replace_strict(
                self.mapping, default=fallback, return_dtype=pl.Int64
            )
        return (
            pl.when(source.is_null()).then(self.missing).otherwise(fallback).alias(name)
        )
