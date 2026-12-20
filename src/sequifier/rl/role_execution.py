"""Managed tensor forwards and collective inference rounds for simulator streams."""

import signal
from contextlib import contextmanager
from dataclasses import dataclass
from time import perf_counter

import torch
from torch import nn

from sequifier.io.actions import transfer_actions
from sequifier.rl.distributions import action_generator
from sequifier.runtime.precision import PrecisionPolicy
from sequifier.training.distributed_strategy import FullyShardedStrategy


class ActionForward(nn.Module):
    """Keep encoding, conditional decoding and distribution parameters in one forward."""

    def __init__(self, policy):
        super().__init__()
        self.policy = policy

    def forward(
        self,
        inputs,
        actions=None,
        *,
        deterministic=False,
        generator=None,
        entropy=False,
        positions=None,
        imitation_loss=None,
        remaining=None,
        per_field=False,
    ):
        if per_field:
            distribution = self.policy.distribution(inputs, positions=positions)
            return distribution.action_log_probs(actions)
        if imitation_loss is not None:
            distribution = self.policy.distribution(inputs, positions=positions)
            return imitation_loss(distribution, actions, remaining)
        return self.policy.score_distribution(
            inputs,
            actions,
            deterministic=deterministic,
            generator=generator,
            entropy=entropy,
            positions=positions,
        )


@dataclass
class RoleCall:
    name: str
    module: nn.Module
    replica: nn.Module
    rounds: "InferenceRounds"
    device: torch.device

    def eval(self):
        self.module.eval()
        return self

    def __call__(self, inputs, *args, **kwargs):
        if self.rounds.active:
            if not self.rounds.sharded:
                return self.rounds.forward(self.replica, inputs, *args, **kwargs)
            # A POSIX evaluation deadline may interrupt an adapter, but must
            # never abandon a partially issued FSDP collective.
            if self.rounds.defer_deadline:
                mask = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGALRM})
                try:
                    return self.rounds.submit(self.name, inputs, args, kwargs)
                finally:
                    signal.pthread_sigmask(signal.SIG_SETMASK, mask)
            return self.rounds.submit(self.name, inputs, args, kwargs)
        return self.rounds.forward(self.module, inputs, *args, **kwargs)


@dataclass(frozen=True)
class _RankFailure:
    message: str


class InferenceRounds:
    """Match forwards while each simulator independently requests its next model role."""

    def __init__(self, strategy, precision: PrecisionPolicy):
        self.strategy = strategy
        self.precision = precision
        self.modules = {}
        self.scoring_seconds = 0.0
        self.defer_deadline = False
        self.sharded = isinstance(strategy, FullyShardedStrategy)
        self.active = False
        self.failure_reported = False

    def forward(self, module, inputs, *args, **kwargs):
        started = perf_counter()
        with self.precision.autocast():
            result = module(inputs, *args, **kwargs)
        self.scoring_seconds += perf_counter() - started
        return result

    def bind(self, name, prepared):
        self.modules[name] = prepared.callable_network
        return RoleCall(
            name,
            prepared.callable_network,
            prepared.network,
            self,
            self.strategy.device
            if self.sharded
            else next(prepared.network.parameters()).device,
        )

    @contextmanager
    def scope(self, *, defer_deadline=False):
        self.defer_deadline = defer_deadline
        self.active = self.strategy.world_size > 1
        self.failure_reported = False
        try:
            yield
        except Exception as error:
            if self.active and not self.failure_reported:
                self.strategy.gather_objects(_RankFailure(str(error)))
            raise
        else:
            if self.active:
                self.submit(None, None, (), {})
        finally:
            self.active = False

    @torch.no_grad()
    def submit(self, name, inputs, args, kwargs):
        # Sampled entropy replays the horizontal action groups through the
        # sharded backbone. Every rank must perform the same number of passes.
        request = (name, kwargs.get("entropy", False)) if name is not None else None
        while True:
            pending = self.strategy.gather_objects(request)
            for rank, remote in enumerate(pending):
                if isinstance(remote, _RankFailure):
                    # Collector cleanup may wrap the exception before scope sees it.
                    self.failure_reported = True
                    raise RuntimeError(
                        f"Inference rank {rank} failed: {remote.message}"
                    )
            chosen = next((item for item in pending if item is not None), None)
            if chosen is None:
                return None
            role, entropy = chosen
            if any(item != chosen for item in pending):
                source = pending.index(chosen)
                template = None
                if self.strategy.rank == source:
                    action = (
                        {key: val.cpu() for key, val in args[0].items()}
                        if role == "critic"
                        else None
                    )
                    template = inputs.to("cpu"), action
                    if self.strategy.device.type == "cuda":
                        torch.cuda.current_stream(self.strategy.device).synchronize()
                history, action = self.strategy.broadcast(template, source)
                if request != chosen:
                    self._dummy_forward(role, history, action, entropy)
                    continue
            return self.forward(self.modules[role], inputs, *args, **kwargs)

    def _dummy_forward(self, role, history, action, entropy):
        device = self.strategy.device
        module = self.modules[role]
        inputs = history.to(device)
        if role == "critic":
            self.forward(module, inputs, transfer_actions(action, device))
        elif role == "value":
            self.forward(module, inputs)
        else:
            # Entropy may sample even when the primary decision is deterministic.
            self.forward(
                module,
                inputs,
                deterministic=True,
                entropy=entropy,
                generator=action_generator(device, 0) if entropy else None,
            )
