"""Train and evaluate a PPO policy through the common Python API."""

import argparse
from pathlib import Path

import yaml

from sequifier.config.train_config import SequifierConfig
from sequifier.config.training_resolution import resolve_training_run
from sequifier.rl.run_state import PolicyRunResult
from sequifier.rl_api import evaluate_policy, load_policy
from sequifier.train import run_training


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config_path", type=Path)
    args = parser.parse_args()
    authored = SequifierConfig.model_validate(
        yaml.safe_load(args.config_path.read_text(encoding="utf-8"))
    )
    config = resolve_training_run(authored)
    result = run_training(config)
    if result is None:
        return
    if not isinstance(result, PolicyRunResult):
        raise ValueError("This example requires a policy-only training plan.")
    actor = load_policy(result.model_path)
    print("Selected return:", result.phases[-1].selected_metric)
    print(evaluate_policy(actor, config.training_plan[0].evaluation))


if __name__ == "__main__":
    main()
