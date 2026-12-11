"""Preview the producing commands of a stage's inputs before the stage itself."""

from pathlib import Path
from shlex import join

from sequifier.planning.artifacts import Decision, brief
from sequifier.planning.catalog import input_changes
from sequifier.planning.dependencies import DependencyIndex


class GlobalPlan:
    def __init__(self, preview, *, overview=False):
        self.preview = preview
        self.overview = overview
        self.indexes = {}
        self.completed = {}
        self.active = set()
        self.blocked = False

    def index(self, project):
        root = project.root.resolve()
        if root not in self.indexes:
            self.indexes[root] = DependencyIndex(root)
        return self.indexes[root]

    def run(self, command, config, *, project=None, source=None):
        invocation = command, Path(config).resolve()
        key = invocation, source.publication if source else None
        if key in self.completed:
            return self.completed[key]
        if key in self.active:
            raise ValueError(f"Circular plan dependency at {command} {config}")
        step = PlanStep(self, command, config, project, source)
        self.active.add(key)
        try:
            self.preview(command, str(config), step)
        except Exception as error:
            missing = error if isinstance(error, FileNotFoundError) else error.__cause__
            if not self.overview and not isinstance(missing, FileNotFoundError):
                raise
            # A missing intermediate can prevent the local planner from resolving
            # its config. Follow the receipt's input versions to its producer.
            decision = Decision("blocked", str(error) or type(error).__name__)
            if isinstance(missing, FileNotFoundError) and step.project is not None:
                paths = [*step.previous, *step.declared]
                if missing.filename:
                    paths.append(missing.filename)
                decision = step.check(step.project.inventory(paths), decision)
            step.show(decision)
            self.blocked = True
        finally:
            self.active.remove(key)
        self.completed[key] = step.decision
        return step.decision


class PlanStep:
    def __init__(self, plan, command, config, project, source):
        self.plan = plan
        self.command = command
        self.label = f"{command} ({config})"
        self.decision: Decision
        self.recorded_producers = {}
        self.source = source
        self.producing_project = project
        self.bind(project, {}, None)
        if source:
            index = plan.index(project)
            for item in source.inputs:
                self.previous[project.name(item.path)] = item.observation
                if item.publication in index.runs:
                    self.recorded_producers[item.publication] = (
                        project,
                        index.runs[item.publication],
                    )

    def bind(self, project, configs, receipt, *, destination=None, declared=()):
        self.project = project
        self.configs = configs
        self.destination = destination
        self.declared = [path for path in declared if path]
        self.has_receipt = bool(receipt)
        receipt = receipt or {}
        self.publication = receipt.get("publication")
        self.previous = receipt.get("inputs", {})
        settings = (
            receipt["settings"] if self.command == "train" and receipt else receipt
        )
        self.previous_configs = settings.get("config_files")

    def check(self, inputs, decision):
        assert self.project is not None
        index = self.plan.index(self.project)
        baseline = {**self.previous, **(self.previous_configs or {})}
        # A producer's config can now select different inputs. Also follow the
        # publication edges of the actual artifact consumed downstream.
        producers = self.recorded_producers.copy()
        for name, stamp in (inputs | self.configs).items():
            source = index.input_producer(name, stamp, baseline.get(name))
            if source is not None:
                producers[source.publication] = self.project, source

        changed = []
        blocked = []
        for project, source in producers.values():
            if not source.config:
                raise ValueError(
                    f"No producing config recorded for {index.describe(source)}"
                )
            producer_config = project.path(source.config)
            # A multi-phase run can consume one of its own committed outputs.
            if source.publication == self.publication or source is self.source:
                continue
            result = self.plan.run(
                source.command, producer_config, project=project, source=source
            )
            if result.action != "skip":
                producer = join([source.command, source.config])
                if self.plan.overview and result.action == "blocked":
                    blocked.append(producer)
                else:
                    changed.append(producer)

        reasons = []
        if blocked:
            reasons.append("upstream blocked: " + brief(blocked))
        if changed:
            reasons.append("upstream work required: " + brief(changed))
        if (
            self.source
            and self.destination
            and Path(self.destination) != self.source.destination
        ):
            reasons.append(
                f"producer destination changed from {self.source.destination} to {self.destination}"
            )
        if self.source and not self.source.current:
            project = self.producing_project
            observed = {project.name(i.path): i.observation for i in self.source.inputs}
            if files := input_changes(project, observed, project.inventory(observed)):
                reasons.append("recorded input changed: " + brief(files))
        if self.previous_configs is not None and (
            files := input_changes(self.project, self.previous_configs, self.configs)
        ):
            reasons.append("config changed: " + brief(files))
        if reasons:
            if decision.reason:
                reasons.append(decision.reason)
            action = "blocked" if blocked or decision.action == "blocked" else "rerun"
            decision = Decision(action, ". ".join(reasons), warnings=decision.warnings)
        return decision

    def show(self, decision, replacement_hint=""):
        self.decision = decision
        if self.plan.overview:
            if replacement_hint and decision.action != "skip":
                self.decision = Decision(
                    decision.action,
                    f"requires --replace. {decision.reason}",
                    warnings=decision.warnings,
                )
            return
        print(self.label)
        decision.show(self.command)
        if replacement_hint and decision.action != "skip":
            print(f"  {replacement_hint}")
