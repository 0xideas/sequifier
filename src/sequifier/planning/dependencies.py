"""Rebuild a project impact index from completed command publications."""

import os
import shlex
from collections import defaultdict, deque
from pathlib import Path

from sequifier.fingerprints import file_checksum, file_stamp
from sequifier.planning.artifacts import brief
from sequifier.planning.dependency_records import recorded_computations


class DependencyIndex:
    def __init__(self, root):
        self.root = Path(root).resolve()
        if not self.root.is_dir():
            raise ValueError(f"Project root is not a directory: {self.root}")
        self.errors = []
        self.unconfirmed = defaultdict(set)
        self.consumers = defaultdict(list)
        self.producers = defaultdict(list)
        self.runs = list(recorded_computations(self.root, self.errors))
        for index, run in enumerate(self.runs):
            for item in run.outputs:
                self.producers[item.path].append((index, item))
            for item in run.inputs:
                if item.kind == "unconfirmed split member":
                    self.unconfirmed[item.path].add(index)
                else:
                    self.consumers[item.path].append((index, item))

    def display(self, path):
        return str(
            path.relative_to(self.root) if path.is_relative_to(self.root) else path
        )

    def direct(self, paths):
        hits = defaultdict(list)
        for path in paths:
            for index, item in self.consumers.get(path, ()):
                hits[index].append(item)
        return hits

    def _status(self, item, current):
        if item.sha256 is None:
            try:
                return (
                    ""
                    if tuple(file_stamp(item.path)) == item.stamp
                    else "source changed"
                )
            except FileNotFoundError:
                return "missing"
        if item.path not in current:
            try:
                stamp = tuple(file_stamp(item.path))
                versions = [
                    *self.consumers[item.path],
                    *self.producers.get(item.path, ()),
                ]
                digest = next(
                    (a.sha256 for _, a in versions if a.stamp == stamp and a.sha256),
                    None,
                )
                if digest is None:
                    if not item.path.is_file():
                        raise ValueError("Expected a regular file")
                    digest = file_checksum(item.path)
                    if tuple(file_stamp(item.path)) != stamp:
                        raise ValueError("Changed during inspection")
                current[item.path] = digest
            except FileNotFoundError:
                current[item.path] = "missing"
            except (OSError, ValueError):
                current[item.path] = "unverified"
        digest = current[item.path]
        if digest in {"missing", "unverified"}:
            return digest
        if digest != item.sha256:
            label = (
                "used earlier contents at this path"
                if item.path in self.producers or item.kind == "model"
                else "source changed"
            )
            return f"{label} ({(item.sha256 or '')[:8]} → {digest[:8]})"
        return ""

    def show_errors(self):
        if self.errors:
            print(
                f"Skipped {len(self.errors)} unreadable or unsupported record locations: "
                + brief(self.display(Path(p)) for p in self.errors)
            )

    def show(self, query):
        path = Path(os.path.abspath(self.root / query))
        if (
            path.is_symlink()
            and path not in self.consumers
            and path not in self.producers
        ):
            path = path.resolve()
        matched = [p for p in self.consumers if p.is_relative_to(path)]
        direct = self.direct(matched)
        print(self.display(path))
        for index, item in self.producers.get(path, ()):
            run = self.runs[index]
            description = item.kind if item.kind != "file" else "output"
            print(
                f"Recorded {description} from {run.command} → {self.display(run.destination)}"
            )
            models = [
                f"{self.display(a.path)} ({a.sha256[:8]})"
                for a in run.inputs
                if a.kind == "model"
                and a.sha256
                and run.output_models.get(path, a.path) == a.path
            ]
            if models:
                print("  Used model: " + brief(models))
        possible = {
            i
            for p, runs in self.unconfirmed.items()
            if p.is_relative_to(path)
            for i in runs
        } - direct.keys()
        if possible:
            print(
                f"Split selection unrecorded for {len(possible)} runs that verified this dataset."
            )
        if not direct:
            print(
                "No confirmed consumers under this project."
                if possible
                else "No recorded consumers under this project."
            )
            self.show_errors()
            return

        # A breadth-first spanning tree puts each consumer at its shortest distance.
        # Follow an output only when the downstream run used that generation.
        def order(index):
            run = self.runs[index]
            return run.command, run.destination

        roots = sorted(direct, key=order)
        queue = deque((i, set(direct[i])) for i in roots)
        evidence = {i: set(direct[i]) for i in roots}
        parents = dict.fromkeys(roots)
        children = defaultdict(list)
        also_via = defaultdict(set)
        expanded = defaultdict(set)
        while queue:
            index, incoming = queue.popleft()
            following = defaultdict(set)
            for output in self.runs[index].affected_outputs(incoming):
                if output in expanded[index]:
                    continue
                expanded[index].add(output)
                for consumer, item in self.consumers.get(output.path, ()):
                    if consumer != index and output.matches(item):
                        following[consumer].add(item)
            for consumer in sorted(following, key=order):
                items = following[consumer]
                if consumer not in parents:
                    parents[consumer] = index
                    children[index].append(consumer)
                if parents[consumer] != index:
                    also_via[consumer].update(item.path for item in items)
                seen = evidence.setdefault(consumer, set())
                if new := items - seen:
                    queue.append((consumer, new))
                    seen.update(new)

        current = {}
        stack = [(i, "", i == roots[-1]) for i in reversed(roots)]
        while stack:
            index, prefix, last = stack.pop()
            run = self.runs[index]
            changed, unchanged = [], []
            primary = [
                a
                for a in evidence[index]
                if a.path not in also_via[index] or a in direct.get(index, ())
            ]
            for item in sorted(primary or evidence[index], key=lambda a: a.path):
                status = self._status(item, current) if index in direct else ""
                reason = self.display(item.path)
                if status:
                    changed.append(f"{reason} ({status})")
                else:
                    unchanged.append(reason)
            destination = self.display(run.destination)
            if run.output_models and all(
                a.path != run.destination for a in expanded[index]
            ):
                destination = brief(
                    self.display(a.path)
                    for a in sorted(expanded[index], key=lambda a: a.path)
                )
            branch = "└─ " if last else "├─ "
            print(
                f"{prefix}{branch}{run.command} → {destination}"
                f"  (uses {brief([*changed, *unchanged])})"
            )
            other = also_via[index] - {item.path for item in primary}
            if other:
                print(
                    f"{prefix}{'   ' if last else '│  '}   also via {brief(self.display(p) for p in sorted(other))}"
                )
            descendants = children[index]
            stack.extend(
                (i, prefix + ("   " if last else "│  "), i == descendants[-1])
                for i in reversed(descendants)
            )
        downstream = len(evidence) - len(direct)
        print(f"{len(direct)} direct, {downstream} downstream.")
        self.show_errors()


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
    index.show_errors()
