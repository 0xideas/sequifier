"""Validation, device transfer and collation for records of named or optional tensors."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, fields
from typing import TypeVar, cast

import torch

Record = TypeVar("Record", bound="TensorRecord")

_SIGNED_INDEX_VIEWS = {
    torch.uint16: torch.int16,
    torch.uint32: torch.int32,
    torch.uint64: torch.int64,
}


class TensorChecks:
    """Read one flag per device and recover specific diagnostics only on failure."""

    def __init__(self):
        self._checks: dict[torch.device, list[tuple[torch.Tensor, str]]] = {}

    def require(self, condition: torch.Tensor, message: str):
        self._checks.setdefault(condition.device, []).append((condition, message))

    def validate(self):
        for checks in self._checks.values():
            flags = torch.stack([condition for condition, _ in checks])
            if not flags.all().item():
                for valid, (_, message) in zip(flags.tolist(), checks, strict=True):
                    if not valid:
                        raise ValueError(message)


@torch.no_grad()
def all_finite(tensors: Iterable[torch.Tensor]) -> bool:
    """Reduce on the device so validation only reads one flag per device."""
    checks: dict[torch.device, list[torch.Tensor]] = {}
    for tensor in tensors:
        checks.setdefault(tensor.device, []).append(torch.isfinite(tensor).all())
    return all(torch.stack(flags).all().item() for flags in checks.values())


def gather_tensor(value: torch.Tensor, indices) -> torch.Tensor:
    # Advanced indexing kernels support signed integers on more backends.
    if signed := _SIGNED_INDEX_VIEWS.get(value.dtype):
        return value.view(signed)[indices].view(value.dtype)
    return value[indices]


def transfer_tensor(
    value: torch.Tensor, device: torch.device, dtype: torch.dtype | None = None
) -> torch.Tensor:
    dtype = value.dtype if dtype is None else dtype
    if device.type == "mps" and dtype == torch.float64:
        dtype = torch.float32
    return value.to(device, dtype=dtype, non_blocking=True)


def _map_tensors(value, operation):
    if value is None:
        return None
    if isinstance(value, dict):
        return {key: _map_tensors(item, operation) for key, item in value.items()}
    if isinstance(value, TensorRecord):
        return type(value)(
            **{
                field.name: _map_tensors(vars(value)[field.name], operation)
                for field in fields(value)
            }
        )
    return operation(value)


@dataclass(frozen=True)
class TensorRecord:
    """Mixin for dataclasses containing tensors, dictionaries and optional fields."""

    def to(self: Record, device: str | torch.device) -> Record:
        target = torch.device(device)
        return cast(
            Record,
            _map_tensors(
                self,
                lambda value: transfer_tensor(value, target),
            ),
        )

    def select_rows(self: Record, indices: torch.Tensor) -> Record:
        return cast(
            Record, _map_tensors(self, lambda value: gather_tensor(value, indices))
        )

    def pin_memory(self: Record) -> Record:
        return cast(Record, _map_tensors(self, lambda value: value.pin_memory()))


def collate_tensor_records(values: Sequence[Record]) -> Record:
    """Concatenate matching records while preserving their concrete type."""
    return cast(Record, _collate(values))


def _collate(values):
    if not values:
        raise ValueError("cannot collate empty tensor records")
    first = values[0]
    if any(type(value) is not type(first) for value in values):
        raise ValueError("tensor records must share types and optional fields")
    if first is None:
        return None
    if isinstance(first, dict):
        if any(value.keys() != first.keys() for value in values):
            raise ValueError("tensor records must share feature and metadata schemas")
        return {key: _collate([value[key] for value in values]) for key in first}
    if isinstance(first, TensorRecord):
        return type(first)(
            **{
                field.name: _collate([vars(value)[field.name] for value in values])
                for field in fields(first)
            }
        )
    return torch.cat(values)
