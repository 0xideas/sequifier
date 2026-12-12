"""Trace path impact and exact publication lineage in the project catalog."""

import os
import shlex
from collections import defaultdict, deque
from pathlib import Path

from sequifier.config.metadata import indexed_reference
from sequifier.planning.artifacts import brief, matches
from sequifier.planning.catalog import recorded_computations


class DependencyIndex:
    def __init__(self, root):
        self.root = Path(root).resolve()
        if not self.root.is_dir():
            raise ValueError(f"Project root is not a directory: {self.root}")
        self.runs = {run.publication: run for run in recorded_computations(self.root)}
        self.consumers = defaultdict(list)
        self.producers = defaultdict(list)
        for key, run in self.runs.items():
            for item in run.outputs:
                self.producers[item.path].append((key, item))
            for item in run.inputs:
                self.consumers[item.path].append((key, item))

    def display(self, path):
        return os.path.relpath(path, self.root)

    def artifact_path(self, name):
        manifest, _ = indexed_reference(self.root / name)
        return Path(os.path.abspath(manifest))

    def input_producer(self, name, current, previous=None):
        path = self.artifact_path(name)
        candidates = self.producers.get(path, ())
        if not candidates:
            return None
        # Prefer the version on disk, then the version this consumer last used.
        # Copied files can retain their version across filesystem identities.
        for stamp in (current, previous):
            if stamp is None:
                continue
            for publication, output in reversed(candidates):
                if output.observation == stamp:
                    return self.runs[output.publication or publication]
            if stamp["kind"] == "file":
                for publication, output in reversed(candidates):
                    if matches(output.observation, stamp, strict=True):
                        return self.runs[output.publication or publication]
        # An edited or missing output can still have a current producing command.
        return next(
            (self.runs[p] for p, _ in reversed(candidates) if self.runs[p].current),
            None,
        )

    def direct(self, paths, versions=None):
        hits = defaultdict(list)
        for path in paths:
            for index, item in self.consumers.get(path, ()):
                if versions is None or item.publication == versions.get(path):
                    hits[index].append(item)
        return hits

    def describe(self, run):
        config = f" ({run.config})" if run.config else ""
        history = "" if run.current else " [historical]"
        return f"{run.command}{config} [{run.publication}]{history}"

    def lineage(self, query, publication=None):
        """Show the upstream versions for one published file, including shared ancestors."""
        path = self.artifact_path(query)
        producers = [self.runs[i] for i, _ in self.producers.get(path, ())]
        if publication is not None:
            producers = [run for run in producers if run.publication == publication]
        if not producers:
            raise ValueError(f"No recorded publication for {self.display(path)}")
        # Show the most recent publication unless a particular generation is selected.
        queue = deque([(producers[-1], path)])
        expanded = set()
        while queue:
            run, output = queue.popleft()
            if (run.publication, output) in expanded:
                continue
            expanded.add((run.publication, output))
            print(f"{self.display(output)} ← {self.describe(run)}")
            for item in run.inputs:
                if (
                    item.kind == "model"
                    and run.output_models.get(output, item.path) != item.path
                ):
                    continue
                source = self.runs.get(item.publication)
                stamp = item.observation or {}
                version = source.publication if source else "observed input"
                if not source and stamp.get("kind") == "file":
                    version = f"{stamp['size']} bytes, mtime_ns={stamp['mtime_ns']}"
                print(f"  {self.display(item.path)} [{version}]")
                if source:
                    queue.append((source, item.path))

    def downstream(self, direct):
        """Follow each affected output version once, even when branches converge."""
        queue = deque(direct.items())
        inputs, outputs = defaultdict(set), defaultdict(set)
        while queue:
            key, incoming = queue.popleft()
            new = set(incoming) - inputs[key]
            if new:
                inputs[key].update(new)
                for output in self.runs[key].affected_outputs(new):
                    if output in outputs[key]:
                        continue
                    outputs[key].add(output)
                    for consumer, item in self.consumers.get(output.path, ()):
                        if consumer != key and item.publication == output.publication:
                            queue.append((consumer, [item]))
        return inputs, outputs

    def show(self, query, publication=None):
        path = self.artifact_path(query)
        matched = [p for p in self.consumers if p.is_relative_to(path)]
        versions = None
        if publication is not None:
            run = self.runs.get(publication)
            if run is None or not any(
                item.path.is_relative_to(path) for item in run.outputs
            ):
                raise ValueError(
                    f"No recorded publication {publication} for {self.display(path)}"
                )
            versions = {
                item.path: item.publication
                for item in run.outputs
                if item.path.is_relative_to(path)
            }
            matched = versions.keys()
        direct = self.direct(matched, versions)
        print(self.display(path))
        for index, item in self.producers.get(path, ()):
            run = self.runs[index]
            if publication and run.publication != publication:
                continue
            description = item.kind if item.kind != "file" else "output"
            print(
                f"Recorded {description} from {self.describe(run)} → {self.display(run.destination)}"
            )
            models = [
                self.display(a.path)
                for a in run.inputs
                if a.kind == "model" and run.output_models.get(path, a.path) == a.path
            ]
            if models:
                print("  Used model: " + brief(models))
        if not direct:
            print("No recorded consumers under this project.")
            return

        inputs, outputs = self.downstream(direct)
        for key, used in inputs.items():
            run = self.runs[key]
            targets = {item.path for item in outputs[key]}
            destination = self.display(run.destination)
            if run.output_models and run.destination not in targets:
                destination = brief(self.display(p) for p in sorted(targets))
            reasons = [
                self.display(p) + ("" if p.exists() else " (missing)")
                for p in sorted({item.path for item in used})
            ]
            relation = "direct" if key in direct else "downstream"
            print(
                f"  {relation}: {self.describe(run)} → {destination} (uses {brief(reasons)})"
            )
        print(f"{len(direct)} direct, {len(inputs) - len(direct)} downstream.")


def publication_notice(project_root, targets, *, members=(), recorded=(), possible=()):
    """Name affected destinations and give an exact impact query for each group."""
    targets = list(dict.fromkeys(Path(p).absolute() for p in targets))
    recorded = set(map(Path, recorded))
    replacing = [p for p in targets if p.exists()]
    restoring = [p for p in targets if p in recorded and p not in replacing]
    possible = sorted({Path(p) for p in possible if Path(p).exists()} - set(targets))
    if not (replacing or restoring or possible):
        return
    index = DependencyIndex(project_root)
    for label, paths in (
        ("Will replace", replacing),
        ("Will restore", restoring),
        ("May replace", possible),
    ):
        if paths:
            print(f"  {label}: {brief(map(index.display, paths))}")
    groups = {}
    for path in [*replacing, *restoring, *possible]:
        paths = [path]
        if path.is_dir():
            paths.extend(p for p in index.consumers if p.is_relative_to(path))
        hits = index.direct(paths)
        if hits:
            groups[path] = len(hits)
    directories = [d for d in targets if d.is_dir()]
    for path in sorted(map(Path, members)):
        if path in index.consumers and not any(
            path.is_relative_to(d) for d in directories
        ):
            groups[path] = len(index.consumers[path])
    for path, count in list(groups.items())[:3]:
        args = ["sequifier", "plan", "--affected-by", index.display(path)]
        if index.root != Path.cwd().resolve():
            args.extend(["--project-root", str(index.root)])
        print(
            f"  {count} recorded consumer{'s' if count != 1 else ''}. Inspect: {shlex.join(args)}"
        )
    if len(groups) > 3:
        print(f"  {len(groups) - 3} more affected paths have recorded consumers.")
