"""Bounded local policy evaluation with independent seeds, adapters and RNG."""

import math
import signal
import statistics
import threading
import time
from contextlib import ExitStack, contextmanager

import torch

from sequifier.diagnostics import InputError, mapping_diff
from sequifier.io.actions import action_record, decode_action
from sequifier.rl.collection import PolicyCursor, PolicyDecision, stream_seed
from sequifier.rl.environment import adapter_identity, load_online_adapter
from sequifier.rl.group_collection import grpo_score
from sequifier.rl.history import history_batch
from sequifier.rl.simulator_workers import SimulatorWorkers
from sequifier.rl.window_storage import device_batch
from sequifier.runtime.random_state import capture_rng_state, restore_rng_state


class EvaluationTimeout(TimeoutError):
    pass


def require_evaluation_timer():
    if (
        threading.current_thread() is not threading.main_thread()
        or "setitimer" not in vars(signal)
    ):
        raise ValueError(
            "bounded local PPO evaluation requires the main thread and a POSIX interval timer"
        )


@contextmanager
def _deadline(seconds):
    require_evaluation_timer()
    previous_handler = signal.getsignal(signal.SIGALRM)
    previous_timer = signal.getitimer(signal.ITIMER_REAL)
    started = time.monotonic()

    def expired(signum, frame):
        raise EvaluationTimeout("PPO evaluation exceeded timeout_seconds")

    signal.signal(signal.SIGALRM, expired)
    try:
        signal.setitimer(signal.ITIMER_REAL, seconds)
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)
        if previous_timer[0] > 0:
            signal.setitimer(
                signal.ITIMER_REAL,
                max(1e-6, previous_timer[0] - (time.monotonic() - started)),
                previous_timer[1],
            )


class _EvaluationCursor(PolicyCursor):
    """Keep GRPO rewards only for the lifetime of one bounded evaluation episode."""

    def __init__(self, actor, adapter, evaluation, seed, score_scale):
        super().__init__(
            actor,
            adapter,
            evaluation.environment.units,
            stream_seed(seed, "evaluation-actions", 0),
            batch_histories=adapter is None,
        )
        self.seed = seed
        self.max_steps = evaluation.max_episode_steps
        self.score_scale = score_scale
        self.rewards = []
        self.score = None

    @property
    def finished(self):
        return self.ended or self.episode_length >= self.max_steps

    def accept_step(self, decision, result):
        step = super().accept_step(decision, result)
        if self.score_scale is not None:
            self.rewards.append(step.reward)
            # Only score a full horizon or an environment boundary. A deadline
            # can interrupt any earlier step, leaving just the partial diagnostics.
            if self.finished:
                self.episode_return = math.fsum(self.rewards)
                self.score = grpo_score(r * self.score_scale for r in self.rewards)
        return step

    def finish(self):
        result = self.last_result
        completed = result is not None and result.terminated
        episode = {
            "seed": self.seed,
            "return": self.episode_return,
            "length": self.episode_length,
            "completed": completed,
            "censored": not completed,
            "success": result.success if result is not None and completed else None,
        }
        score = self.episode_return if self.score_scale is None else self.score
        self.close()
        return episode, score


def _serial_episodes(actor, evaluation, adapter, episodes, score_scale):
    for index, seed in enumerate(evaluation.seeds):
        cursor = _EvaluationCursor(actor, adapter, evaluation, seed, score_scale)
        try:
            cursor.reset(
                adapter.reset(stream_seed(seed, "evaluation-reset", 0)),
                f"evaluation-{index}",
            )
            while not cursor.finished:
                cursor.step(
                    cursor.decide(
                        deterministic=evaluation.action_selection == "deterministic",
                        compute_entropy=False,
                    )
                )
        finally:
            episodes[index] = cursor.finish()


@torch.no_grad()
def _batch_decisions(actor, cursors, deterministic):
    inputs = history_batch(
        cursors[0].history.spec, (cursor.history.frames for cursor in cursors)
    )
    with device_batch(inputs, actor.device) as batch:
        records, scores, _ = actor.action_scores(
            batch,
            deterministic=deterministic,
            generator=[cursor.generator for cursor in cursors],
            entropy=False,
        )
        records = {name: tensor.cpu() for name, tensor in records.items()}
        for row, score in enumerate(scores.tolist()):
            action = action_record(records, row)
            yield PolicyDecision(
                decode_action(action, actor.config), action, score, 0, 0
            )


def _step_slots(actor, active, workers, deterministic, width):
    slots = sorted(active)
    decisions = {}
    for start in range(0, len(slots), width):
        group = slots[start : start + width]
        batch = _batch_decisions(actor, [active[i][1] for i in group], deterministic)
        for slot, decision in zip(group, batch, strict=True):
            workers.send(slot, "step", decision.domain_action)
            decisions[slot] = decision
    for slot, decision in decisions.items():
        active[slot][1].accept_step(decision, workers.receive(slot))


def _parallel_episodes(actor, evaluation, workers, episodes, score_scale):
    # Slot ownership can change after any step. Seed streams and result ordering
    # belong to the requested episode index, independent of slot assignment.
    active = {}
    next_index = 0
    deterministic = evaluation.action_selection == "deterministic"

    def finish(slot):
        index, cursor = active.pop(slot)
        episodes[index] = cursor.finish()

    try:
        while active or next_index < len(evaluation.seeds):
            resetting = []
            for slot in range(len(workers)):
                if slot in active or next_index == len(evaluation.seeds):
                    continue
                index = next_index
                seed = evaluation.seeds[index]
                cursor = _EvaluationCursor(actor, None, evaluation, seed, score_scale)
                active[slot] = (index, cursor)
                next_index += 1
                reset_seed = stream_seed(seed, "evaluation-reset", 0)
                workers.send(slot, "reset", reset_seed)
                resetting.append(slot)
            for slot in resetting:
                index, cursor = active[slot]
                cursor.reset(workers.receive(slot), f"evaluation-{index}")
            _step_slots(
                actor,
                active,
                workers,
                deterministic,
                evaluation.parallel.inference_batch_size,
            )
            for slot, (_, cursor) in list(active.items()):
                if cursor.finished:
                    finish(slot)
    finally:
        for slot in list(active):
            finish(slot)


def evaluate_policy(
    actor,
    evaluation,
    *,
    forbidden_adapter=None,
    expected_identity=None,
    score_scale=None,
):
    """Evaluate synchronously with stochastic layers disabled; completed returns exclude censored episodes.

    The timeout covers adapter creation/reset/steps for the entire evaluation.
    Adapters must release resources promptly from close().
    """
    require_evaluation_timer()
    if evaluation.environment.units != actor.units:
        raise InputError(
            f"Evaluation environment units differ from the policy: {mapping_diff(actor.units, evaluation.environment.units)}"
        )
    saved_random = capture_rng_state(actor.device)
    training_modes = {module: module.training for module in actor.modules()}
    started = time.monotonic()
    records = {}
    timed_out = False
    try:
        actor.eval()
        with ExitStack() as cleanup, _deadline(evaluation.timeout_seconds):
            adapter = load_online_adapter(evaluation.environment)
            if adapter is forbidden_adapter:
                raise ValueError(
                    "evaluation factory returned the live training adapter"
                )
            cleanup.callback(adapter.close)
            if options := getattr(evaluation, "parallel", None):
                workers = SimulatorWorkers(
                    evaluation.environment,
                    min(options.workers, len(evaluation.seeds)),
                    options.timeout_seconds,
                    options.threads_per_worker,
                    adapter_identity(adapter, expected_identity),
                    mode="evaluation",
                )
                cleanup.callback(workers.close)
                _parallel_episodes(actor, evaluation, workers, records, score_scale)
            else:
                if expected_identity is not None:
                    adapter_identity(adapter, expected_identity)
                _serial_episodes(actor, evaluation, adapter, records, score_scale)
    except EvaluationTimeout:
        timed_out = True
    finally:
        for module, training in training_modes.items():
            module.training = training
        restore_rng_state(actor.device, saved_random)
    ordered = [records[index] for index in sorted(records)]
    episodes = [episode for episode, _ in ordered]
    completed = [episode for episode in episodes if episode["completed"]]
    returns = [episode["return"] for episode in completed]
    lengths = [episode["length"] for episode in completed]
    successes = [episode["success"] for episode in completed]
    result = {
        "mean_completed_return": statistics.fmean(returns) if returns else None,
        "return_std": statistics.pstdev(returns) if returns else None,
        "return_min": min(returns) if returns else None,
        "return_max": max(returns) if returns else None,
        "mean_completed_length": statistics.fmean(lengths) if lengths else None,
        "mean_length": statistics.fmean(episode["length"] for episode in episodes)
        if episodes
        else None,
        "completed_count": len(completed),
        "censored_count": len(episodes) - len(completed),
        "unattempted_count": len(evaluation.seeds) - len(episodes),
        "timed_out": timed_out,
        "episodes": episodes,
        "seconds": time.monotonic() - started,
        "action_selection": evaluation.action_selection,
    }
    if successes and all(success is not None for success in successes):
        result["success_rate"] = statistics.fmean(successes)
    # Keep partial results for diagnostics, but only compare full seed sets.
    all_seeds_evaluated = not timed_out and len(episodes) == len(evaluation.seeds)
    if evaluation.monitor.metric == "score_mean" or score_scale is not None:
        result["score_mean"] = (
            statistics.fmean(score for _, score in ordered)
            if all_seeds_evaluated
            else None
        )
    result["selection_metric"] = evaluation.monitor.metric
    result["selection_value"] = (
        result.get(evaluation.monitor.metric) if all_seeds_evaluated else None
    )
    result["selection_available"] = result["selection_value"] is not None
    return result
