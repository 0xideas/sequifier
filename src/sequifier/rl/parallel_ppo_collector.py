"""Persistent independent PPO trajectories with centrally batched policy decisions."""

from dataclasses import replace

import torch

from sequifier.io.actions import action_record, decode_action
from sequifier.rl.collection import PolicyDecision, stream_seed
from sequifier.rl.history import history_batch
from sequifier.rl.ppo_buffer import PPOBufferBuilder, PPORolloutBuffer, compute_gae
from sequifier.rl.ppo_collector import PPOCollector
from sequifier.rl.simulator_workers import SimulatorWorkers
from sequifier.rl.window_storage import device_batch


class ParallelPPOCollector:
    def __init__(self, actor, value, adapter, phase, seed, *, stream, count, identity):
        self.actor, self.value, self.phase = actor, value, phase
        self.options = phase.collection.parallel
        self.slots = [
            PPOCollector(
                actor,
                value,
                adapter,
                phase,
                stream_seed(seed, "ppo-slot", index),
                stream=f"{stream or 0}-slot-{index}",
            )
            for index in range(count)
        ]
        for slot in self.slots:
            slot.cursor.batch_histories = True
        self.workers = SimulatorWorkers(
            phase.collection.environment,
            count,
            self.options.timeout_seconds,
            self.options.threads_per_worker,
            identity,
            mode="ppo",
        )

    @property
    def reset_count(self):
        return sum(slot.reset_count for slot in self.slots)

    def state_dict(self):
        return [slot.state_dict() if slot.reset_count else None for slot in self.slots]

    def load_state_dict(self, states, *, exact):
        for slot, state in zip(self.slots, states, strict=True):
            if state is not None:
                slot.load_state_dict(state, exact=exact)

    def snapshot_state(self):
        states = []
        for i, slot in enumerate(self.slots):
            if slot.reset_count:
                self.workers.send(i, "snapshot_state")
                states.append(self.workers.receive(i))
            else:
                states.append(None)
        return {"slots": states}

    def restore_state(self, snapshot):
        for i, state in zip(range(len(self.slots)), snapshot["slots"], strict=True):
            if state is not None:
                self.workers.send(i, "restore_state", state)
                self.workers.receive(i)

    def _inputs(self, indices):
        histories = [self.slots[i].cursor.history for i in indices]
        return device_batch(
            history_batch(histories[0].spec, (h.frames for h in histories)),
            self.actor.device,
        )

    def _dispatch_actions(self, indices):
        with self._inputs(indices) as inputs:
            records, scores, entropies = self.actor.action_scores(
                inputs,
                generator=[self.slots[i].cursor.generator for i in indices],
                entropy=True,
            )
            estimates = self.value(inputs)
            metrics = torch.stack((scores, entropies, estimates), dim=1).cpu().tolist()
            actions = {name: tensor.cpu() for name, tensor in records.items()}
        decisions = []
        for row, (slot, (score, entropy, value)) in enumerate(zip(indices, metrics)):
            action = action_record(actions, row)
            decision = PolicyDecision(
                decode_action(action, self.actor.config), action, score, entropy, value
            )
            self.workers.send(slot, "step", decision.domain_action)
            decisions.append(decision)
        return decisions

    @torch.no_grad()
    def collect(self, horizon, policy_version, *, storage=None, normalize=None):
        if self.actor.ppo_policy_version != policy_version:
            raise ValueError("collection policy generation disagrees with the actor")
        self.actor.eval()
        self.value.eval()
        count = min(horizon, len(self.slots))
        builders, refs, completed = {}, {}, []
        batch_size = self.options.inference_batch_size
        for start in range(0, horizon, count):
            active = list(range(min(count, horizon - start)))
            resets = [i for i in active if self.slots[i].cursor.ended]
            for i in resets:
                slot = self.slots[i]
                self.workers.send(
                    i,
                    "reset",
                    stream_seed(slot.seed, "training-reset", slot.reset_count),
                )
            for i in resets:
                slot = self.slots[i]
                slot.cursor.reset(
                    self.workers.receive(i), f"{slot.prefix}-{slot.reset_count}"
                )
                if i in builders:
                    refs[i] = builders[i].append_frame(slot.cursor.history.current)
            for i in active:
                if i not in builders:
                    slot = self.slots[i]
                    builders[i] = PPOBufferBuilder(
                        self.actor.config,
                        policy_version,
                        len(range(i, horizon, count)),
                        slot.cursor.history.frames,
                        self.phase.collection.max_buffer_bytes,
                    )
                    refs[i] = len(builders[i].frames) - 1
            self._account(builders, storage)
            decisions = []
            for first in range(0, len(active), batch_size):
                decisions.extend(
                    self._dispatch_actions(active[first : first + batch_size])
                )
            outcomes = []
            for i, decision in zip(active, decisions):
                cursor = self.slots[i].cursor
                frame = cursor.history.current
                outcomes.append(
                    (frame, cursor.accept_step(decision, self.workers.receive(i)))
                )
            live = [
                i for i, (_, result) in zip(active, outcomes) if not result.terminated
            ]
            successors = {}
            for first in range(0, len(live), batch_size):
                indices = live[first : first + batch_size]
                with self._inputs(indices) as inputs:
                    successors.update(zip(indices, self.value(inputs).tolist()))
            for i, decision, (frame, result) in zip(active, decisions, outcomes):
                refs[i] = self.slots[i].record(
                    builders[i],
                    refs[i],
                    decision,
                    result,
                    float(successors.get(i, 0)),
                    frame,
                    completed,
                )
            self._account(builders, storage)
        ends = []
        frames, decisions = [], []
        for builder in builders.values():
            offset = len(frames)
            decisions.extend(
                replace(d, frame=d.frame + offset, successor=d.successor + offset)
                for d in builder.decisions
            )
            frames.extend(builder.frames)
            ends.append(len(decisions) - 1)

        advantages, targets = compute_gae(
            decisions,
            self.phase.gamma,
            self.phase.gae_lambda,
            self.phase.normalize_advantages if normalize is None else normalize,
        )
        return PPORolloutBuffer(
            self.actor.config,
            policy_version,
            tuple(frames),
            tuple(decisions),
            advantages,
            targets,
            self._account(builders, storage),
            frozenset(ends),
        ), completed

    def _account(self, builders, storage):
        size = sum(
            max(b.estimated_bytes, b.used_bytes + b.decision_bytes)
            for b in builders.values()
        )
        if size > self.phase.collection.max_buffer_bytes:
            raise ValueError("Parallel PPO exceeds max_buffer_bytes")
        if storage is not None:
            storage.resize(size)
        return size

    def close(self):
        self.workers.close()
        for slot in self.slots:
            slot.close()
