import math
from abc import ABC
from functools import lru_cache
from typing import Any, ClassVar, Optional

import numpy as np
import torch
from torch import Tensor

from sequifier.config.column_names import NEXT_ACTION_OFFSET
from sequifier.config.depth_layout import depth_mask_metadata_key
from sequifier.io.tensors import gather_tensor
from sequifier.runtime.random_streams import training_generator
from sequifier.special_tokens import SPECIAL_TOKEN_IDS
from sequifier.typechecking import beartype


class Objective(ABC):
    """Closed internal interface for built-in training objectives."""

    name: ClassVar[str]
    forward_looking: ClassVar[bool] = True
    uses_causal_attention: ClassVar[bool] = True

    @beartype
    def __init__(self, config: Optional[Any] = None) -> None:
        self.config = config

    @classmethod
    @beartype
    def default_target_offset(cls) -> int:
        return 1

    @classmethod
    @beartype
    def default_prediction_length(cls, context_length: int) -> int:
        return 1

    @classmethod
    @beartype
    def validate_window_view(cls, context_length: int, target_offset: int) -> None:
        if target_offset < 1:
            raise ValueError(
                "Causal, final_value, and next_occurrence views require "
                "target_offset >= 1"
            )

    @classmethod
    @beartype
    def validate_prediction_length(
        cls,
        prediction_length: int,
        context_length: int,
        *,
        usage: str = "training/inference",
    ) -> None:
        return None

    @classmethod
    @beartype
    def build_attention_mask_policy(cls, context_length: int) -> Tensor:
        if cls.uses_causal_attention:
            return torch.triu(
                torch.ones(context_length, context_length) * float("-inf"),
                diagonal=1,
            )
        return torch.zeros(context_length, context_length)

    @beartype
    def prepare_batch(
        self,
        data_batch: dict[str, Tensor],
        targets_batch: dict[str, Tensor],
        metadata_batch: dict[str, Tensor],
        eval_seed: Optional[int] = None,
    ) -> tuple[dict[str, Tensor], dict[str, Tensor], dict[str, Tensor]]:
        return data_batch, targets_batch, metadata_batch

    @beartype
    def build_loss_mask(self, metadata: dict[str, Tensor]) -> Tensor:
        valid_mask = metadata["target_valid_mask"].bool()

        if "bert_mask" in metadata:
            valid_mask = valid_mask & metadata["bert_mask"].bool()

        if "sample_valid_mask" in metadata:
            sample_valid_mask = metadata["sample_valid_mask"].bool()

            if sample_valid_mask.ndim != 1:
                raise ValueError("sample_valid_mask must have shape [batch_size].")
            if sample_valid_mask.shape[0] != valid_mask.shape[0]:
                raise ValueError(
                    "sample_valid_mask batch dimension does not match target_valid_mask."
                )

            valid_mask = valid_mask & sample_valid_mask.unsqueeze(1)

        return valid_mask

    @beartype
    def transform_targets_for_loss(
        self,
        targets: dict[str, Tensor],
        valid_mask: Tensor,
    ) -> tuple[dict[str, Tensor], Tensor]:
        return targets, valid_mask

    @beartype
    def target_values_for_loss(
        self, target_column: str, targets: dict[str, Tensor]
    ) -> Tensor:
        return targets[target_column]

    @beartype
    def baseline_prediction_values(
        self,
        target_column: str,
        data: dict[str, Tensor],
        targets: dict[str, Tensor],
        target_column_type: str,
    ) -> Tensor:
        if target_column in data:
            return data[target_column].transpose(0, 1)
        if target_column_type == "real":
            return torch.zeros_like(targets[target_column]).transpose(0, 1)
        return torch.full_like(
            targets[target_column], SPECIAL_TOKEN_IDS.unknown
        ).transpose(0, 1)

    @classmethod
    @beartype
    def item_positions(
        cls,
        start_positions: np.ndarray,
        context_length: int,
        prediction_length: int,
    ) -> np.ndarray:
        base_positions = start_positions + context_length
        position_offsets = np.arange(-prediction_length + 1, 1)
        repeated_bases = np.repeat(base_positions, prediction_length)
        tiled_offsets = np.tile(position_offsets, len(start_positions))
        return repeated_bases + tiled_offsets


class CausalObjective(Objective):
    name = "causal"


class PolicyObjective(CausalObjective):
    """History through row i predicts the action recorded on row i + 1.

    Episode-based learners supply this already-aligned action to the decoder.
    Stored supervised windows gather it using the physical target offset.
    """

    name = "policy"

    @classmethod
    @beartype
    def validate_window_view(cls, context_length: int, target_offset: int) -> None:
        if target_offset != NEXT_ACTION_OFFSET:
            raise ValueError("Policy views require target_offset=1")

    @beartype
    def build_loss_mask(self, metadata: dict[str, Tensor]) -> Tensor:
        # A valid action target needs a real observation at the decision position.
        valid = super().build_loss_mask(metadata)
        return valid & metadata["attention_valid_mask"].bool()


class FinalValueObjective(CausalObjective):
    name = "final_value"

    @beartype
    def target_values_for_loss(
        self, target_column: str, targets: dict[str, Tensor]
    ) -> Tensor:
        target_values = targets[target_column]
        return target_values[:, -1:].expand_as(target_values)


class NextOccurrenceObjective(CausalObjective):
    name = "next_occurrence"

    @beartype
    def __init__(self, config: Any) -> None:
        super().__init__(config)
        next_occurrence_config = config.learning.next_occurrence_config

        self.next_occurrence_column = next_occurrence_config.column_name
        self.next_occurrence_target_ids = next_occurrence_config.target_ids(
            config.interface
        )

    @beartype
    def transform_targets_for_loss(
        self,
        targets: dict[str, Tensor],
        valid_mask: Tensor,
    ) -> tuple[dict[str, Tensor], Tensor]:
        column = self.next_occurrence_column
        trigger_values = targets[column].long()
        target_ids = torch.tensor(
            self.next_occurrence_target_ids, device=trigger_values.device
        )
        matches = (trigger_values.unsqueeze(-1) == target_ids).any(dim=-1)
        if matches.ndim == 3:
            if self.config is None:
                raise ValueError("Depth-aware next occurrence targets require a config")
            layout = self.config.depth_layouts.column_to_layout[column]
            slots = targets[f"target_depth_valid_mask:{layout}"]
            matches = (matches & slots).any(dim=-1)
        occurrence_mask = matches & valid_mask.bool()
        hidden = targets.get(f"target_observation_mask:{column}")
        if hidden is not None:
            occurrence_mask &= ~hidden

        batch_size, seq_len = occurrence_mask.shape
        position_ids = torch.arange(
            seq_len, device=trigger_values.device, dtype=torch.int64
        ).unsqueeze(0)
        position_ids = position_ids.expand(batch_size, seq_len)
        sentinel_positions = torch.full(
            (batch_size, seq_len),
            seq_len,
            device=trigger_values.device,
            dtype=torch.int64,
        )
        occurrence_positions = torch.where(
            occurrence_mask, position_ids, sentinel_positions
        )
        next_positions = torch.cummin(
            occurrence_positions.flip(dims=[1]), dim=1
        ).values.flip(dims=[1])
        has_next_occurrence = next_positions < seq_len
        next_occurrence_mask = valid_mask.bool() & has_next_occurrence
        gather_indices = next_positions.clamp_max(seq_len - 1)

        rows = torch.arange(batch_size, device=trigger_values.device)[:, None]
        projected_targets = {
            name: gather_tensor(tensor, (rows, gather_indices))
            for name, tensor in targets.items()
        }

        return projected_targets, next_occurrence_mask


class BERTObjective(Objective):
    name = "bert"
    forward_looking = False
    uses_causal_attention = False

    @staticmethod
    def can_mask(count: int, length: int, probability: float) -> bool:
        """A probability of k / length must permit exactly k masked positions."""
        return count / length <= probability

    @classmethod
    @beartype
    def default_target_offset(cls) -> int:
        return 0

    @classmethod
    @beartype
    def default_prediction_length(cls, context_length: int) -> int:
        return context_length

    @classmethod
    @beartype
    def validate_window_view(cls, context_length: int, target_offset: int) -> None:
        if target_offset != 0:
            raise ValueError("BERT views require target_offset=0")

    @classmethod
    @beartype
    def validate_prediction_length(
        cls,
        prediction_length: int,
        context_length: int,
        *,
        usage: str = "training/inference",
    ) -> None:
        if prediction_length != context_length:
            if usage == "training":
                raise ValueError(
                    "For BERT training, model.prediction_length must be equal "
                    "to context_length "
                    f"(got prediction_length={prediction_length}, "
                    f"context_length={context_length})."
                )
            if usage == "inference":
                raise ValueError(
                    "For BERT inference, prediction_length must be equal to "
                    "context_length "
                    f"(got prediction_length={prediction_length}, "
                    f"context_length={context_length})."
                )
            raise ValueError(
                "For BERT training/inference, prediction_length must be equal to "
                f"context_length (got prediction_length={prediction_length}, "
                f"context_length={context_length})."
            )

    @beartype
    def prepare_batch(
        self,
        data_batch: dict[str, Tensor],
        targets_batch: dict[str, Tensor],
        metadata_batch: dict[str, Tensor],
        eval_seed: Optional[int] = None,
    ) -> tuple[dict[str, Tensor], dict[str, Tensor], dict[str, Tensor]]:
        return apply_bert_masking(
            data_batch,
            targets_batch,
            metadata_batch,
            self.config,
            eval_seed,
        )

    @beartype
    def build_loss_mask(self, metadata: dict[str, Tensor]) -> Tensor:
        valid_mask = super().build_loss_mask(metadata)
        if "bert_mask" not in metadata:
            raise ValueError("BERT loss masking requires metadata['bert_mask']")
        return valid_mask & metadata["bert_mask"].bool()

    @beartype
    def baseline_prediction_values(
        self,
        target_column: str,
        data: dict[str, Tensor],
        targets: dict[str, Tensor],
        target_column_type: str,
    ) -> Tensor:
        # Persistence can only copy the predecessor the model actually observed.
        previous = (
            super()
            .baseline_prediction_values(
                target_column, data, targets, target_column_type
            )
            .roll(1, dims=0)
        )
        previous[0] = (
            SPECIAL_TOKEN_IDS.unknown if target_column_type == "categorical" else 0.0
        )
        return previous

    @classmethod
    @beartype
    def item_positions(
        cls,
        start_positions: np.ndarray,
        context_length: int,
        prediction_length: int,
    ) -> np.ndarray:
        base_positions = start_positions
        position_offsets = np.arange(0, prediction_length)
        repeated_bases = np.repeat(base_positions, prediction_length)
        tiled_offsets = np.tile(position_offsets, len(start_positions))
        return repeated_bases + tiled_offsets


OBJECTIVE_REGISTRY: dict[str, type[Objective]] = {
    CausalObjective.name: CausalObjective,
    PolicyObjective.name: PolicyObjective,
    BERTObjective.name: BERTObjective,
    FinalValueObjective.name: FinalValueObjective,
    NextOccurrenceObjective.name: NextOccurrenceObjective,
}
OBJECTIVE_NAME_MESSAGE = (
    "'causal', 'bert', 'policy', 'final_value', and 'next_occurrence'"
)
ALLOWED_OBJECTIVE_NAMES = frozenset(OBJECTIVE_REGISTRY)


@beartype
def get_objective_class(name: str) -> type[Objective]:
    try:
        return OBJECTIVE_REGISTRY[name]
    except KeyError as exc:
        raise ValueError(
            f"Only {OBJECTIVE_NAME_MESSAGE} are allowed, found {name}"
        ) from exc


@beartype
def create_objective(config: Any) -> Objective:
    return get_objective_class(config.training_objective)(config)


@beartype
def target_offset_for_objective(name: str, configured_target_offset: int = 1) -> int:
    objective_class = get_objective_class(name)
    if objective_class.default_target_offset() == 0:
        return 0
    return configured_target_offset


@beartype
def forward_objective_names() -> frozenset[str]:
    return frozenset(
        name
        for name, objective_class in OBJECTIVE_REGISTRY.items()
        if objective_class.forward_looking
    )


@lru_cache(maxsize=8)
def _bert_mask_budgets(
    seq_len: int, probability: float, device: torch.device
) -> Tensor:
    # Each extra valid position can grow the budget by at most one. Compare
    # shares as in preflight, then use only integer indexing on the device.
    budgets = [0]
    for length in range(1, seq_len + 1):
        count = budgets[-1]
        if BERTObjective.can_mask(count + 1, length, probability):
            count += 1
        budgets.append(count)
    return torch.tensor(budgets, device=device, dtype=torch.long)


@beartype
def _build_bert_span_mask(
    valid_mask: Tensor,
    masking_probability: float,
    span_distribution: Any,
    *,
    generator: Optional[torch.Generator] = None,
) -> Tensor:
    """Construct exact-budget, non-overlapping BERT span masks."""
    valid_mask = valid_mask.bool()
    batch_size, seq_len = valid_mask.shape
    device = valid_mask.device

    valid_lengths = valid_mask.sum(dim=1, dtype=torch.long)
    budgets = _bert_mask_budgets(seq_len, masking_probability, device)[valid_lengths]

    max_spans = max(1, math.ceil(seq_len * masking_probability))
    sampled_lengths = span_distribution.sample(
        (batch_size, max_spans),
        device=device,
        generator=generator,
    )
    sampled_lengths = sampled_lengths.to(torch.long).clamp_min_(1)

    used_before = sampled_lengths.cumsum(dim=1) - sampled_lengths
    remaining = (budgets[:, None] - used_before).clamp_min(0)
    span_lengths = torch.minimum(sampled_lengths, remaining)

    n_spans = (span_lengths > 0).sum(dim=1)
    total_gap_length = valid_lengths - budgets

    # Uniformly permute the span markers among the unmasked tokens. Expanding
    # each marker to its sampled length gives every legal gap allocation the
    # same probability, including zero gaps at either end of the sequence.
    slots = torch.arange(seq_len, device=device)
    priorities = torch.rand((batch_size, seq_len), device=device, generator=generator)
    priorities.masked_fill_(slots >= (total_gap_length + n_spans)[:, None], torch.inf)
    order = priorities.argsort(dim=1)[:, :max_spans]
    span_slot = torch.arange(order.shape[1], device=device)
    marker_positions = order.masked_fill(span_slot >= n_spans[:, None], seq_len)
    marker_positions = marker_positions.sort(dim=1).values
    span_starts = marker_positions - span_slot + used_before
    span_starts = span_starts.masked_fill(span_slot >= n_spans[:, None], seq_len)
    span_ends = span_starts + span_lengths

    compact_position = valid_mask.to(torch.long).cumsum(dim=1) - 1
    compact_position = compact_position.clamp_min(0)

    started_spans = torch.searchsorted(
        span_starts.contiguous(),
        compact_position.contiguous(),
        right=True,
    )
    ended_spans = torch.searchsorted(
        span_ends.contiguous(),
        compact_position.contiguous(),
        right=True,
    )

    return valid_mask & (started_spans > ended_spans)


@beartype
def apply_bert_masking(
    data_batch: dict[str, Tensor],
    targets_batch: dict[str, Tensor],
    metadata_batch: Optional[dict[str, Tensor]],
    config: Any,
    eval_seed: Optional[int] = None,
) -> tuple[dict[str, Tensor], dict[str, Tensor], dict[str, Tensor]]:
    """Apply BERT span corruption and attach prediction masks."""
    if not metadata_batch or "attention_valid_mask" not in metadata_batch:
        raise ValueError("BERT masking requires metadata['attention_valid_mask']")

    valid_mask = metadata_batch["attention_valid_mask"].bool()
    batch_size, seq_len = valid_mask.shape
    device = valid_mask.device

    depth_layouts = config.depth_layouts
    depth_column_layout = depth_layouts.column_to_layout if depth_layouts else {}
    target_layouts = set()
    for target_name, target in targets_batch.items():
        expected = tuple(valid_mask.shape)
        if target_name in depth_column_layout:
            layout_name = depth_column_layout[target_name]
            target_layouts.add(layout_name)
            layout = depth_layouts[layout_name]
            expected = (*expected, layout.max_depth_length)
        if target.shape != expected:
            raise ValueError(
                f"BERT target {target_name!r} has shape {target.shape}; "
                f"expected {expected}"
            )

    generator = (
        training_generator(device)
        if eval_seed is None
        else torch.Generator(device=device).manual_seed(eval_seed)
    )

    bert_spec = config.learning.bert_spec
    if bert_spec is None:
        raise ValueError("bert_spec must be configured for BERT training")

    # Spend the corruption budget only where at least one label is available.
    eligible = valid_mask & metadata_batch.get("target_valid_mask", valid_mask).bool()
    unavailable = None
    for name in targets_batch:
        hidden = metadata_batch.get(f"target_observation_mask:{name}")
        if hidden is None:
            break  # This target is available at every valid position.
        unavailable = hidden if unavailable is None else unavailable & hidden
    else:
        if unavailable is not None:
            eligible &= ~unavailable
    bert_mask = _build_bert_span_mask(
        eligible,
        bert_spec.masking_probability,
        bert_spec.span_masking,
        generator=generator,
    )

    replacement = bert_spec.replacement_distribution
    p_masked = replacement.masked
    p_random = replacement.random

    replacement_probs = torch.rand(
        (batch_size, seq_len),
        device=device,
        generator=generator,
    )

    mask_token_mask = bert_mask & (replacement_probs < p_masked)
    random_token_mask = (
        bert_mask
        & (replacement_probs >= p_masked)
        & (replacement_probs < (p_masked + p_random))
    )

    output_metadata = {key: tensor.detach() for key, tensor in metadata_batch.items()}
    if target_layouts:
        # A depth target includes occupancy. Corrupt every physical slot together
        # so the input attention mask cannot reveal which children are labels.
        replaced = mask_token_mask | random_token_mask
        if "observation_mask" in metadata_batch:
            replaced &= ~metadata_batch["observation_mask"]
        for layout_name in target_layouts:
            key = depth_mask_metadata_key(layout_name)
            if key in output_metadata:
                output_metadata[key] = output_metadata[key] | replaced.unsqueeze(-1)

    masked_data = dict(data_batch)
    for col, tensor in data_batch.items():
        if col.startswith("__image:"):
            view = col.removeprefix("__image:")
            frame_valid = metadata_batch[f"__image_mask:{view}"].bool()
            output = tensor.clone()
            if p_masked > 0.0:
                masked_frames = mask_token_mask[:, :, None] & frame_valid
                output[masked_frames] = 0
            if p_random > 0.0:
                random_pixels = torch.randint(
                    0,
                    256,
                    tensor.shape,
                    device=tensor.device,
                    dtype=tensor.dtype,
                    generator=generator,
                )
                random_frames = random_token_mask[:, :, None] & frame_valid
                output = torch.where(
                    random_frames[:, :, :, None, None, None], random_pixels, output
                )
            masked_data[col] = output
            continue

        masked = mask_token_mask
        random = random_token_mask
        hidden = metadata_batch.get(f"input_observation_mask:{col}")
        if hidden is not None:
            random = random & ~hidden
        if col in depth_column_layout:
            layout_name = depth_column_layout[col]
            slot_valid = output_metadata[depth_mask_metadata_key(layout_name)].bool()
            masked = masked[:, :, None] & slot_valid
            random = random[:, :, None] & slot_valid

        if col in config.categorical_columns:
            # Torch does not implement masked writes for all unsigned storage dtypes.
            output = tensor.to(torch.int64, copy=True)
            if p_masked > 0.0:
                output.masked_fill_(masked, SPECIAL_TOKEN_IDS.mask)
            if p_random > 0.0:
                random_tokens = torch.randint(
                    SPECIAL_TOKEN_IDS.user_start,
                    config.n_classes[col],
                    tensor.shape,
                    device=device,
                    generator=generator,
                )
                output = torch.where(random, random_tokens, output)
            masked_data[col] = output.to(tensor.dtype)
        elif col in config.real_columns:
            output = tensor.clone()
            if p_masked > 0.0:
                output.masked_fill_(masked, 0.0)
            if p_random > 0.0:
                random_noise = torch.randn(
                    tensor.shape, device=device, dtype=tensor.dtype, generator=generator
                )
                output = torch.where(random, random_noise, output)
            masked_data[col] = output

    detached_targets = {col: tensor.detach() for col, tensor in targets_batch.items()}
    output_metadata["bert_mask"] = bert_mask
    output_metadata["attention_valid_mask"] = valid_mask

    return masked_data, detached_targets, output_metadata
