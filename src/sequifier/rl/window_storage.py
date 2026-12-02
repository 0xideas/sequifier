"""Account for reconstructed windows through collation, transfer and scoring."""

from contextlib import contextmanager
from dataclasses import fields

from sequifier.io.tensors import TensorRecord
from sequifier.runtime.resource_accounting import allocation


def tensor_storage_bytes(value, seen=None):
    if seen is None:
        seen = set()
    if value is None:
        return 0
    if isinstance(value, dict):
        return sum(tensor_storage_bytes(item, seen) for item in value.values())
    if isinstance(value, TensorRecord):
        return sum(
            tensor_storage_bytes(vars(value)[field.name], seen)
            for field in fields(value)
        )
    storage = value.untyped_storage()
    identity = storage._cdata
    if identity in seen:
        return 0
    seen.add(identity)
    return storage.nbytes()


@contextmanager
def device_batch(batch, device):
    """Transfer an already assembled minibatch and account for its backing storage."""
    with allocation("reconstructed_windows") as storage:
        moved = batch.to(device)
        if storage.accounting is not None:
            seen = set()
            size = tensor_storage_bytes(moved, seen)
            storage.resize(size + tensor_storage_bytes(batch, seen))
            storage.resize(size)
        del batch
        yield moved
