"""Rank-local random draws for training inputs and evaluation masks."""

import hashlib

import torch


def rank_seed(seed: int, rank: int) -> int:
    if rank == 0:
        return seed
    key = f"sequifier-input:{seed}:{rank}".encode()
    return int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "big") % (2**63)


def training_generator(device: torch.device | str) -> torch.Generator | None:
    """Split a draw from the checkpointed CPU stream without reseeding the model."""
    if not torch.distributed.is_initialized():
        return None
    seed = torch.empty((), dtype=torch.int64, device="cpu").random_().item()
    return torch.Generator(device=device).manual_seed(
        rank_seed(seed, torch.distributed.get_rank())
    )
