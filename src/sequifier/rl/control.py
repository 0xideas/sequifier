"""Minimal deterministic categorical control environment for local PPO examples.

The observation alternates between -1 and +1. Matching its sign earns +1;
choosing the other action earns -1. An episode lasts eight actions by default.
A random policy has expected return zero and the optimal return is the horizon.
"""

import math
import random

from sequifier.contract_versions import ContractVersions
from sequifier.rl.environment import (
    EnvironmentCapabilities,
    OnlineEnvironmentAdapterBase,
    OnlineResetResult,
    OnlineStepResult,
)


class CategoricalControlAdapter(OnlineEnvironmentAdapterBase):
    inference_isolated_snapshot = True
    implementation_id = (
        f"sequifier.categorical-control.v{ContractVersions.CATEGORICAL_CONTROL}"
    )
    capabilities = EnvironmentCapabilities(
        seeded_reset=True,
        exact_snapshot=True,
        group_start="scenario",
        reproducible_group_start=True,
        group_start_randomness="independent",
    )

    def __init__(self, horizon=8):
        if not isinstance(horizon, int) or isinstance(horizon, bool) or horizon <= 0:
            raise ValueError("control horizon must be a positive integer")
        self.horizon = horizon
        self.step_id = 0
        self.cue = 1.0
        self.correct = 0
        self.ended = True

    def reset(self, seed):
        self.cue = random.Random(seed).choice((-1.0, 1.0))
        self.step_id, self.correct = 0, 0
        self.ended = False
        return OnlineResetResult({"cue": self.cue})

    def reset_from_observation(self, initial, seed):
        cue = initial.observation.get("cue")
        if (
            set(initial.observation) != {"cue"}
            or not isinstance(cue, (int, float))
            or not math.isclose(abs(cue), 1.0, rel_tol=1e-6)
            or initial.static_inputs
            or initial.units
        ):
            raise ValueError("control seed requires only a cue of -1 or +1")
        self.reset(seed)
        # Echo the decoded seed exactly and keep the simulator state at ±1.
        self.cue = math.copysign(1.0, cue)
        return OnlineResetResult({"cue": cue})

    def create_group_start(self, seed):
        return {"cue": random.Random(seed).choice((-1.0, 1.0)), "horizon": self.horizon}

    def reset_group(self, token, rollout_seed):
        if token.get("horizon") != self.horizon or token.get("cue") not in {-1.0, 1.0}:
            raise ValueError("incompatible control group-start token")
        self.step_id, self.correct, self.ended = 0, 0, False
        self.cue = token["cue"]
        return OnlineResetResult({"cue": self.cue})

    def step(self, action):
        if (
            self.ended
            or set(action) != {"action"}
            or action["action"] not in {"left", "right"}
        ):
            raise ValueError(
                "control requires a live episode and one left/right action"
            )
        correct = action["action"] == ("right" if self.cue > 0 else "left")
        self.correct += int(correct)
        self.step_id += 1
        self.cue = -self.cue
        self.ended = self.step_id == self.horizon
        return OnlineStepResult(
            {"cue": self.cue},
            1.0 if correct else -1.0,
            terminated=self.ended,
            success=self.correct == self.horizon if self.ended else None,
        )

    def snapshot_state(self):
        return {
            "horizon": self.horizon,
            "step_id": self.step_id,
            "cue": self.cue,
            "correct": self.correct,
            "ended": self.ended,
        }

    def restore_state(self, state):
        if (
            state["horizon"] != self.horizon
            or not 0 <= state["step_id"] <= self.horizon
            or state["cue"] not in {-1.0, 1.0}
            or not 0 <= state["correct"] <= state["step_id"]
            or not isinstance(state["ended"], bool)
        ):
            raise ValueError("incompatible control snapshot")
        self.step_id, self.cue = state["step_id"], state["cue"]
        self.correct, self.ended = state["correct"], state["ended"]

    def close(self):
        pass
