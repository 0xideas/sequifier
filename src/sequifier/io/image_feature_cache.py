"""Transient image metadata and scoped identities for owned policy frames."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from itertools import count

IMAGE_CACHE_PREFIX = "__image_cache_id:"
# The batch builder aliases an image mask under this key only after proving
# that every frame is present, before the mask moves to an accelerator.
IMAGE_DENSE_PREFIX = "__image_dense:"
_identities: ContextVar[Iterator[int] | None] = ContextVar(
    "sequifier_image_feature_cache", default=None
)


def image_feature_cache_enabled():
    return _identities.get() is not None


def new_image_identity():
    identities = _identities.get()
    assert identities is not None
    return next(identities)


@contextmanager
def image_identity_scope(enabled, *, rank=0, world_size=1):
    # Idle ranks replay other ranks' batches. Keep frame IDs disjoint across
    # the cache lifetime while reserving zero for padded slots.
    identities = count(rank + 1, world_size) if enabled else None
    token = _identities.set(identities)
    try:
        yield
    finally:
        _identities.reset(token)
