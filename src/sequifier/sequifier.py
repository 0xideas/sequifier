from argparse import SUPPRESS, ArgumentParser, ArgumentTypeError
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from sequifier.diagnostics import InputError, validation_message
from sequifier.docs import docs
from sequifier.hyperparameter_search import hyperparameter_search
from sequifier.infer import infer
from sequifier.make import make
from sequifier.preprocess import preprocess
from sequifier.train import train
from sequifier.typechecking import beartype
from sequifier.visualize_training import visualize_training


class ConfigArgumentParser(ArgumentParser):
    """Parse only explicitly declared command options."""

    def __init__(self, *args: Any, **kwargs: Any):
        kwargs.setdefault("allow_abbrev", False)
        super().__init__(*args, **kwargs)


def parse_seed(value: str) -> int | str:
    if value == "random":
        return value
    try:
        return int(value)
    except ValueError as error:
        raise ArgumentTypeError("seed must be an integer or random") from error


def parse_boolean(value: str) -> bool:
    if value not in {"true", "false"}:
        raise ArgumentTypeError("boolean overrides must be true or false")
    return value == "true"


@beartype
def build_args_config(args: Any) -> dict[str, Any]:
    """Build config overrides from parsed CLI args."""

    args_config = {
        k: v
        for k, v in vars(args).items()
        if v is not None
        and k
        not in [
            "command",
            "debug",
            "config_path",
            "plan_command",
            "global_scope",
            "strict",
            "apply_new_defaults",
            "replace",
        ]
    }
    if "selected_columns" in args_config:
        if (
            len(args_config["selected_columns"]) == 1
            and args_config["selected_columns"][0] == "None"
        ):
            args_config["selected_columns"] = None

    if "input_columns" in args_config:
        if (
            len(args_config["input_columns"]) == 1
            and args_config["input_columns"][0] == "None"
        ):
            args_config["input_columns"] = None

    return args_config


@beartype
def setup_parser() -> ArgumentParser:
    """Build the sequifier CLI parser."""
    parser = ConfigArgumentParser()
    parser.add_argument(
        "--debug", action="store_true", help="Show tracebacks for input errors"
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    parser_make = subparsers.add_parser("make", help="Set up sequifier project")
    parser_make.add_argument("project_name", type=str)
    parser_docs = subparsers.add_parser("docs", help="Print sequifier documentation")
    parser_docs.add_argument(
        "topic",
        nargs="?",
        choices=("train", "preprocess", "infer", "policy"),
        help="Show documentation for one command (default: all documentation)",
    )
    parser_preprocess = subparsers.add_parser(
        "preprocess", help="Run the preprocessing step"
    )
    parser_train = subparsers.add_parser(
        "train",
        help="Train supervised models or ordered imitation learning, IQL, PPO, DPO and GRPO policy phases",
    )
    parser_infer = subparsers.add_parser("infer", help="Run the inference step")
    parser_hyperparameter_search = subparsers.add_parser(
        "hyperparameter-search", help="Run hyperparamter search"
    )
    parser_visualize_training = subparsers.add_parser(
        "visualize-training", help="Visualize training losses"
    )

    for subparser, default_config in [
        (parser_preprocess, "configs/preprocess.yaml"),
        (parser_train, "configs/train.yaml"),
        (parser_infer, "configs/infer.yaml"),
        (parser_hyperparameter_search, "configs/hyperparameter-search.yaml"),
    ]:
        subparser.add_argument(
            "config_path",
            nargs="?",
            metavar="CONFIG_PATH",
            default=default_config,
            help="Path to the config file (default: %(default)s)",
        )

    for subparser in [parser_preprocess, parser_train, parser_infer]:
        subparser.add_argument(
            "--seed", type=parse_seed, help="Integer run seed, or random"
        )

    parser_preprocess.add_argument(
        "--preprocessing-data-path",
        type=str,
    )
    parser_preprocess.add_argument("--storage", choices=("windows", "indexed"))
    parser_preprocess.add_argument("--output-path", type=str)
    parser_infer.add_argument(
        "--output-path", help="Override the table output path or rollout manifest path"
    )
    parser_infer.add_argument("--data-path", type=str)
    parser_infer.add_argument("--input-layout", choices=["auto", "raw", "indexed"])
    parser_infer.add_argument(
        "--input-columns",
        type=str,
        nargs="+",
        help="Space-separated list of input columns (e.g. --input-columns col1 col2)",
    )

    for subparser in [parser_train, parser_hyperparameter_search]:
        subparser.add_argument("--skip-metadata", action="store_true")

    parser_preprocess.add_argument(
        "--selected-columns",
        type=str,
        nargs="+",
        help="Space-separated list of selected columns",
    )
    parser_train.add_argument("--model-name", type=str)
    parser_train.add_argument(
        "--replace",
        action="store_true",
        help="If the finished model exists, purge this config's outputs before training",
    )
    for subparser in (parser_train, parser_infer, parser_preprocess):
        subparser.add_argument("--run", type=yaml.safe_load)
    parser_train.add_argument("--plan", type=yaml.safe_load)
    parser_train.add_argument("--phases", type=yaml.safe_load)

    parser_infer.add_argument("--model-paths", type=str, nargs="+")
    parser_infer.add_argument(
        "--replace",
        action="store_true",
        help="If inference outputs exist, purge this config's outputs before inference",
    )
    parser_infer.add_argument("--enforce-determinism", type=parse_boolean, default=None)
    parser_infer.add_argument(
        "--action-selection", choices=("deterministic", "stochastic")
    )
    parser_infer.add_argument("--task", choices=("forecast", "policy", "embedding"))
    parser_infer.add_argument("--dataset", type=str)
    parser_infer.add_argument("--view", type=str)
    parser_infer.add_argument("--model-interface", type=str)

    parser_visualize_training.add_argument(
        "models",
        type=str,
        help=(
            "Model name, hyperparameter search name, comma-separated names, "
            "or path to txt file containing model names"
        ),
    )
    parser_visualize_training.add_argument(
        "--log-scale",
        action="store_true",
        help="Use a logarithmic scale on the y-axis",
    )
    parser_visualize_training.add_argument(
        "--bucket-training-batches",
        type=int,
        help="Bucket the training batches by taking the average loss over a specified number of batches. Must be a multiple of the logged batch interval.",
    )

    parser_visualize_training.add_argument(
        "--project-root",
        type=str,
        default=".",
        help="Path to the project root directory.",
    )

    purge = subparsers.add_parser(
        "purge",
        help="Remove outputs produced by config files",
        usage="%(prog)s (CONFIG_PATH | --global)",
    )
    scope = purge.add_mutually_exclusive_group(required=True)
    scope.add_argument(
        "config_path",
        nargs="?",
        metavar="CONFIG_PATH",
        help="Config whose outputs to remove",
    )
    scope.add_argument(
        "--global",
        dest="global_scope",
        action="store_true",
        help="Purge outputs of all existing configs in the project",
    )

    plan = subparsers.add_parser(
        "plan",
        help="Summarize project state or preview a stage",
        description="Summarize configs/ and their upstream work, or select a stage for a detailed preview.",
    )
    queries = plan.add_mutually_exclusive_group()
    queries.add_argument(
        "--affected-by",
        metavar="PATH",
        help="Show recorded consumers of a file or directory",
    )
    queries.add_argument(
        "--lineage",
        metavar="PATH",
        help="Show the input versions used to produce an artifact",
    )
    plan.add_argument(
        "--publication",
        metavar="ID",
        help="Select an artifact publication for the query",
    )
    plan.add_argument(
        "--project-root",
        help="Project directory for the overview or catalog query (default: current directory)",
    )
    for command in (plan, parser_preprocess, parser_train, parser_infer):
        command.add_argument(
            "--strict",
            action="store_true",
            default=SUPPRESS,
            help="Compare file metadata. Copies must preserve modification times for strict reuse.",
        )
        command.add_argument(
            "--apply-new-defaults",
            action="store_true",
            default=SUPPRESS,
            help="Rerun when the installed Sequifier version derives different effective settings.",
        )
    steps = plan.add_subparsers(dest="plan_command")
    plan_parsers = [plan]
    for name, parent in (
        ("preprocess", parser_preprocess),
        ("train", parser_train),
        ("infer", parser_infer),
    ):
        plan_parsers.append(steps.add_parser(name, parents=[parent], add_help=False))
    for subparser in plan_parsers:
        subparser.add_argument(
            "--global",
            dest="global_scope",
            action="store_true",
            default=SUPPRESS,
            help="Preview producing commands recursively and report downstream reruns",
        )

    return parser


def preview_global_plan(parser, args, commands):
    from sequifier.planning.global_plan import GlobalPlan

    def preview(command, config_path, step):
        prior = parser.parse_args(["plan", command, config_path])
        # Each stage has its own config and accepts a subset of the CLI overrides.
        shared = vars(prior).keys() & vars(args).keys()
        if command != args.plan_command:
            # Preprocessing and inference own separate destinations.
            shared.discard("output_path")
        for name in shared - {"plan_command", "config_path", "project_root"}:
            setattr(prior, name, getattr(args, name))
        commands[command](prior, build_args_config(prior), preview=True, lineage=step)

    overview = args.plan_command is None
    plan = GlobalPlan(preview, overview=overview)
    try:
        if overview:
            from sequifier.planning.overview import show_overview

            root = Path(args.project_root or ".")
            if not (root / "configs").is_dir():
                parser.error(f"No configs directory in {root.resolve()}")
            if show_overview(plan, root):
                parser.exit(1)
        else:
            plan.run(args.plan_command, args.config_path)
    except (OSError, ValueError) as error:
        if args.debug:
            raise
        parser.exit(1, f"{validation_message(error)}\n")
    if plan.blocked:
        parser.exit(1)


@beartype
def main() -> None:
    """
    Main function to run the Sequifier CLI.
    """
    parser = setup_parser()
    args = parser.parse_args()
    try:
        run_command(parser, args)
    except (InputError, ValidationError, FileNotFoundError) as error:
        if args.debug:
            raise
        parser.exit(1, f"{args.command}: {validation_message(error)}\n")


def run_command(parser, args):
    if args.command == "purge":
        from sequifier.purge import purge

        try:
            count = purge(args.config_path)
        except (FileNotFoundError, ValueError) as error:
            if args.debug:
                raise
            parser.error(validation_message(error))
        else:
            print(f"Removed {count} artifact{'s' if count != 1 else ''}.")
        return

    if args.command == "plan":
        if args.publication and not (args.lineage or args.affected_by):
            parser.error("--publication requires --lineage or --affected-by")
        if args.plan_command is None and (args.affected_by or args.lineage):
            if getattr(args, "global_scope", False):
                parser.error("--global requires a plan subcommand")
            from sequifier.planning.dependencies import DependencyIndex

            try:
                index = DependencyIndex(args.project_root or ".")
                if args.lineage:
                    index.lineage(args.lineage, args.publication)
                else:
                    index.show(args.affected_by, args.publication)
            except ValueError as error:
                if args.debug:
                    raise
                parser.error(validation_message(error))
            return
        if args.plan_command is not None and (
            args.lineage is not None
            or args.affected_by is not None
            or args.project_root is not None
        ):
            parser.error(
                "use plan {preprocess,train,infer} or plan {--affected-by,--lineage} PATH [--project-root ROOT]"
            )

    if args.command == "docs":
        docs(args.topic)
        return

    if args.command != "hyperparameter-search":
        args_config = build_args_config(args)

        stage = args.plan_command if args.command == "plan" else args.command
        if args.command == "plan" or stage in {"preprocess", "train", "infer"}:
            from sequifier.planning.artifacts import (
                Comparison,
                FinishedOutputExistsError,
                comparing,
            )

            options = Comparison(
                getattr(args, "strict", False),
                getattr(args, "apply_new_defaults", False),
            )
            commands = {"preprocess": preprocess, "train": train, "infer": infer}
            try:
                with comparing(options):
                    if stage is None or (
                        args.command == "plan" and getattr(args, "global_scope", False)
                    ):
                        preview_global_plan(parser, args, commands)
                        return
                    commands[stage](args, args_config, preview=args.command == "plan")
            except FinishedOutputExistsError as error:
                if args.debug:
                    raise
                parser.exit(1, f"{error}\n")
        elif args.command == "make":
            make(args)
        elif args.command == "visualize-training":
            visualize_training(args)
    elif args.command == "hyperparameter-search":
        hyperparameter_search(args.config_path, args.skip_metadata)


if __name__ == "__main__":
    main()
