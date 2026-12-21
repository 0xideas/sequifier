from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from sequifier.typechecking import beartype


@dataclass(frozen=True)
class SpecialTokenIds:
    unknown: int = 0
    other: int = 1
    mask: int = 2

    @property
    @beartype
    def user_start(self) -> int:
        return max(asdict(self).values()) + 1

    @property
    @beartype
    def labels_by_id(self) -> dict[int, str]:
        return {
            self.unknown: "[unknown]",
            self.other: "[other]",
            self.mask: "[mask]",
        }

    @property
    @beartype
    def ids_by_label(self) -> dict[str, int]:
        return {label: id_ for id_, label in self.labels_by_id.items()}


SPECIAL_TOKEN_IDS = SpecialTokenIds()
SPECIAL_TOKEN_LABELS = frozenset(SPECIAL_TOKEN_IDS.ids_by_label.keys())
SPECIAL_TOKEN_ID_VALUES = frozenset(SPECIAL_TOKEN_IDS.labels_by_id.keys())
SPECIAL_TOKEN_NAMES = ("unknown", "other", "mask")
ONNX_CATEGORICAL_TARGET_CODECS_KEY = "sequifier.categorical_target_codecs"


@beartype
def bert_mask_index(objective: str, decoder_ids: Sequence[int]) -> int | None:
    """Return the decoder index excluded from BERT predictions, if present."""
    if objective != "bert" or SPECIAL_TOKEN_IDS.mask not in decoder_ids:
        return None
    return decoder_ids.index(SPECIAL_TOKEN_IDS.mask)


@beartype
def validate_special_token_ids(
    special_token_ids: Mapping[str, Any],
    source: str = "metadata",
) -> dict[str, int]:
    """Validate persisted special token IDs against runtime constants."""
    expected = SPECIAL_TOKEN_IDS.ids_by_label

    try:
        normalized = {str(label): int(id_) for label, id_ in special_token_ids.items()}
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError(
            f"{source} special_token_ids must be a mapping from token labels to integer IDs."
        ) from exc

    if normalized != expected:
        raise ValueError(
            f"{source} special_token_ids must match the sequifier runtime constants. "
            f"Expected {expected}, found {dict(special_token_ids)}."
        )

    return normalized


@beartype
def resolve_categorical_decoder_ids(
    target_columns: Sequence[str],
    target_column_types: Mapping[str, str],
    n_classes: Mapping[str, int],
    configured_tokens: Mapping[str, Sequence[str]],
) -> dict[str, list[int]]:
    """Return decoder-index-to-global-ID mappings for categorical targets."""
    resolved = {}
    for column in target_columns:
        if target_column_types[column] != "categorical":
            continue
        tokens = configured_tokens.get(column, ())
        token_ids = {
            "unknown": SPECIAL_TOKEN_IDS.unknown,
            "other": SPECIAL_TOKEN_IDS.other,
            "mask": SPECIAL_TOKEN_IDS.mask,
        }
        ids = [
            token_ids[name] for name in SPECIAL_TOKEN_NAMES if name in tokens
        ] + list(range(SPECIAL_TOKEN_IDS.user_start, n_classes[column]))
        if not ids:
            raise ValueError(f"Categorical target {column!r} has no decoder classes.")
        resolved[column] = ids
    return resolved
