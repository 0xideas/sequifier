"""Policy observations in the native supervised metric tables."""

from sequifier.rl.metric_accounting import MetricAccounting
from sequifier.training.metrics import StructuredMetricWriters

# Optimizer objectives are means over the items actually scored by the algorithm.
_ITEM_MEANS = {
    "actor_loss",
    "value_loss",
    "critic_loss",
    "policy_loss",
    "loss",
    "advantage_mean",
    "weight_mean",
    "weight_cap_fraction",
    "entropy",
    "approximate_kl",
    "clip_fraction",
    "old_policy_approximate_kl",
    "sampled_reference_penalty",
}
_SCORED = {
    "ppo": "scored_decisions",
    "iql": "scored_decisions",
    "policy_imitation": "scored_decisions",
    "grpo": "scored_trajectories",
    "dpo": "scored_pairs",
}
_PRIMARY = {
    "ppo": "policy_loss",
    "iql": "actor_loss",
    "grpo": "loss",
    "dpo": "training_dpo_loss",
}


def training_log_due(session, final):
    interval = session.context.run.parent.run.logging.log_interval_iterations or 10
    return final or session.stopping.triggered or session.transaction % interval == 0


class PolicyMetrics:
    def __init__(self, config, identity):
        self.writer = StructuredMetricWriters(
            config.project_root,
            config.model_name,
            0,
            study_name=config.study_name,
            class_share_columns=config.class_share_columns,
            metric_tables=config.parent.run.logging.metric_tables,
        )
        self.diagnostics = config.parent.run.logging.rollout_diagnostics
        self.run_id = identity.run_id
        self.session_id = identity.session_id
        self.window: dict = {}

    def record_diagnostic(self, session, event, payload):
        if not self.diagnostics:
            return
        phase = session.context.phase
        self.writer.write_rollout_diagnostic(
            run_id=self.run_id,
            session_id=self.session_id,
            phase=phase.name,
            algorithm=phase.algorithm,
            iteration=session.transaction,
            global_step=session.global_step,
            event=event,
            payload=payload,
        )

    def record(
        self,
        session,
        values,
        *,
        elapsed_seconds,
        validation=False,
        primary=None,
        initial=False,
        final=False,
        source=None,
    ):
        phase = session.context.phase
        scalars = {
            k: None if v is None else float(v)
            for k, v in values.items()
            if (v is None or isinstance(v, (int, float))) and k != "initial"
        }
        if validation:
            scalars[primary] = values.get(primary)
            rates = {
                role: float(update.optimizer.param_groups[0]["lr"])
                for role, update in session.optimization.items()
            }
            self._write(
                session,
                scalars,
                primary,
                rates,
                elapsed_seconds,
                validation=True,
                initial=initial,
                source=source,
                target_metrics=values.get("target_metrics"),
                target_counts=values.get("target_counts"),
                class_distributions=values.get("class_distributions"),
            )
            return

        window = self.window
        counter = _SCORED[phase.algorithm]
        weight = values[counter]
        means = MetricAccounting(totals=window.setdefault("totals", {}))
        for name, value in scalars.items():
            if value is None:
                continue
            if name in _ITEM_MEANS or name.startswith("training_"):
                means.add(name, value * weight, weight)
            elif name.endswith("_seconds"):
                means.add(name, value, 1)
        for metric, fields in values.get("target_metrics", {}).items():
            for target, value in fields.items():
                count = values["target_counts"][metric][target]
                means.add(metric, (value or 0) * count, count, target)
        window["seconds"] = window.get("seconds", 0.0) + elapsed_seconds
        window["iterations"] = window.get("iterations", 0) + 1
        window["items"] = window.get("items", 0) + weight
        window.update(latest=scalars, rates=session.used_learning_rates)
        if training_log_due(session, final):
            self.flush(session)

    def merge_fields(self, fields):
        MetricAccounting(totals=self.window.setdefault("totals", {})).merge(fields)

    def flush(self, session):
        window = self.window
        if not window:
            return
        phase = session.context.phase
        primary = (
            f"training_{phase.loss.metric}"
            if phase.algorithm == "policy_imitation"
            else _PRIMARY[phase.algorithm]
        )
        values = MetricAccounting(totals=window["totals"]).observation(
            session.context.actor
        )
        targets = values.pop("target_metrics", {})
        counts = values.pop("target_counts", {})
        scalars = {
            **window["latest"],
            **values,
            _SCORED[phase.algorithm]: window["items"],
            "window_iterations": window["iterations"],
        }
        self._write(
            session,
            scalars,
            primary,
            window["rates"],
            window["seconds"] / window["iterations"],
            validation=False,
            target_metrics=targets,
            target_counts=counts,
        )
        self.window = {}

    def _write(
        self,
        session,
        scalars,
        primary,
        rates,
        elapsed_seconds,
        *,
        validation,
        source=None,
        **options,
    ):
        phase = session.context.phase
        self.writer.phase, self.writer.algorithm = phase.name, phase.algorithm
        scalars.update(
            {
                f"{role}_learning_rate": rate
                for role, rate in rates.items()
                if role != "actor"
            }
        )
        sources = phase.data_sources
        refs = (
            [source]
            if source
            else (sources.evaluation if validation else sources.training)
        )
        datasets = {ref.dataset for ref in refs}
        self.writer.write_observation(
            run_id=self.run_id,
            session_id=self.session_id,
            epoch=session.epoch,
            iteration=session.transaction,
            batches_total=session.iteration_budget,
            global_step=session.global_step,
            dataset=datasets.pop() if len(datasets) == 1 else None,
            part=refs[0].part if len(refs) == 1 else None,
            source_detail=source is not None,
            validation=validation,
            values=scalars,
            primary=primary,
            learning_rate=rates["actor"],
            elapsed_seconds=elapsed_seconds,
            **options,
        )
