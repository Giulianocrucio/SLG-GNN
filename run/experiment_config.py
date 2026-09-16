"""Compose thesis configurations and define the experiment grid."""

import argparse
import itertools
import json
from dataclasses import dataclass
from pathlib import Path

import yaml
from yacs.config import CfgNode

from graphgym.config import cfg as graphgym_cfg


RUN_DIR = Path(__file__).resolve().parent
REPO_DIR = RUN_DIR.parent
CONFIG_DIR = RUN_DIR / "configs" / "grid"
RESULTS_DIR = RUN_DIR / "results" / "grid"
BASE_CFG = graphgym_cfg.clone()


def read_yaml(path):
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError("Expected a YAML mapping in {}".format(path))
    return data


DATASET_DEFS = {
    path.stem: read_yaml(path)
    for path in sorted((CONFIG_DIR / "datasets").glob("*.yaml"))
}
MODEL_DEFS = read_yaml(CONFIG_DIR / "models.yaml")["models"]
GRID = read_yaml(CONFIG_DIR / "thesis_grid.yaml")["spaces"]

DATASETS = tuple(DATASET_DEFS)
MODELS = tuple(MODEL_DEFS)
TASKS = tuple(dict.fromkeys(
    task
    for dataset in DATASET_DEFS.values()
    for task in dataset.get("tasks", [])
))


@dataclass(frozen=True)
class Experiment:
    """One fully resolved GraphGym run."""

    name: str
    label: str
    directory: Path
    config: CfgNode
    repeat: int

    @property
    def config_path(self):
        return self.directory / "_configs" / (self.name + ".yaml")


def definitions(dataset, model, task):
    dataset_def = DATASET_DEFS[dataset]
    model_def = MODEL_DEFS[model]
    tasks = dataset_def.get("tasks", [])

    if tasks and task is None:
        raise ValueError("--task is required for {}".format(dataset))
    if task and task not in tasks:
        raise ValueError("Unknown task {} for {}".format(task, dataset))
    if not tasks and task is not None:
        raise ValueError("--task is only valid for a synthetic dataset")
    if dataset_def["family"] not in model_def["families"]:
        raise ValueError("{} is not a thesis model for {}".format(model, dataset))
    return dataset_def, model_def


def compose_config(dataset, model, task=None, parameters=None):
    """Merge dataset and model fragments with GraphGym's YACS API."""
    dataset_def, model_def = definitions(dataset, model, task)
    family = dataset_def["family"]
    fragments = [
        dataset_def["config"],
        dataset_def["profiles"][model_def["dataset_profile"]],
        model_def.get("config", {}),
        model_def.get("family_config", {}).get(family, {}),
        model_def.get("dataset_config", {}).get(dataset, {}),
    ]

    config = BASE_CFG.clone()
    for fragment in fragments:
        config.merge_from_other_cfg(CfgNode(fragment))
    config.seed = 0

    overrides = {}
    if task:
        overrides["dataset.substructure_task"] = task
    overrides.update(parameters or {})
    config.merge_from_list([
        item
        for key, value in overrides.items()
        for item in (key, value)
    ])
    return config


def grid_candidates(dataset, model):
    """Expand one model's axes from thesis_grid.yaml."""
    family = DATASET_DEFS[dataset]["family"]
    axes = GRID[family]["models"][model]
    return [
        {
            key: value
            for axis, value in zip(axes, values)
            for key in axis["keys"]
        }
        for values in itertools.product(*(axis["values"] for axis in axes))
    ]


def selected_parameters(dataset, model, task=None):
    selected = read_yaml(CONFIG_DIR / "selected" / (dataset + ".yaml"))
    models = (
        selected["models"]
        if task is None
        else selected["tasks"][task]["models"]
    )
    if model not in models:
        raise ValueError("No selected parameters for {}/{}".format(dataset, model))
    return models[model]


def save_config(config, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    text = config.dump() if isinstance(config, CfgNode) else yaml.safe_dump(
        config, sort_keys=False
    )
    path.write_text(text, encoding="utf-8")


def save_selection(dataset, model, parameters, task=None):
    path = CONFIG_DIR / "selected" / (dataset + ".yaml")
    selected = read_yaml(path)
    models = (
        selected["models"]
        if task is None
        else selected["tasks"][task]["models"]
    )
    models[model] = parameters
    save_config(selected, path)
    return path


def thesis_suite():
    for dataset, dataset_def in DATASET_DEFS.items():
        for task in dataset_def.get("tasks", [None]):
            for model, model_def in MODEL_DEFS.items():
                if dataset_def["family"] in model_def["families"]:
                    yield dataset, model, task


def result_dir(root, stage, dataset, model, task=None):
    parts = [stage, dataset]
    if task:
        parts.append(task)
    return root.joinpath(*parts, model)


def make_experiment(args, stage, dataset, model, task, parameters, name):
    repeat = 1 if args.smoke_test else args.repeat
    root = args.out_dir / "smoke" if args.smoke_test else args.out_dir
    directory = result_dir(root, stage, dataset, model, task)
    config = compose_config(dataset, model, task, parameters)

    config.out_dir = str(directory)
    config.device = args.device
    config.train.auto_resume = True
    config.train.ckpt_clean = False
    if args.smoke_test:
        config.optim.max_epoch = 2

    label_parts = [stage, dataset]
    if task:
        label_parts.append(task)
    label_parts.extend([model, name])
    return Experiment(
        name=name,
        label="/".join(label_parts),
        directory=directory,
        config=config,
        repeat=repeat,
    )


def experiment_jobs(args):
    """Yield the resolved configurations requested by the command line."""
    if args.command == "search":
        definitions(args.dataset, args.model, args.task)
        candidates = grid_candidates(args.dataset, args.model)
        if args.smoke_test:
            candidates = candidates[:1]
        for index, parameters in enumerate(candidates):
            name = "candidate_{:04d}".format(index)
            yield make_experiment(
                args, "search", args.dataset, args.model, args.task,
                parameters, name
            )
        return

    if args.command == "run":
        definitions(args.dataset, args.model, args.task)
        parameters = selected_parameters(args.dataset, args.model, args.task)
        yield make_experiment(
            args, "selected", args.dataset, args.model, args.task,
            parameters, "run"
        )
        return

    if args.smoke_test:
        raise ValueError(
            "Smoke-test one configuration instead: run --dataset zinc "
            "--model gcn --smoke-test"
        )
    for dataset, model, task in thesis_suite():
        parameters = selected_parameters(dataset, model, task)
        yield make_experiment(
            args, "selected", dataset, model, task, parameters, "run"
        )


def select_best(args):
    """Record the candidate with the best aggregated validation metric."""
    base = compose_config(args.dataset, args.model, args.task)
    metric, mode = base.metric_best, base.metric_agg
    directory = result_dir(
        args.out_dir, "search", args.dataset, args.model, args.task
    )

    completed = []
    for index, parameters in enumerate(grid_candidates(args.dataset, args.model)):
        result = (
            directory
            / "candidate_{:04d}".format(index)
            / "agg"
            / "val"
            / "best.json"
        )
        if result.is_file():
            stats = json.loads(result.read_text(encoding="utf-8"))
            completed.append((float(stats[metric]), parameters))

    if not completed:
        raise ValueError("No completed search results in {}".format(directory))

    choose = min if mode == "argmin" else max
    value, parameters = choose(completed, key=lambda item: item[0])
    path = save_selection(args.dataset, args.model, parameters, args.task)
    print("Selected validation {}={}: {}".format(metric, value, path))


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def add_experiment_arguments(parser):
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--task", choices=TASKS)


def add_execution_arguments(parser):
    parser.add_argument("--repeat", type=positive_int, default=3)
    parser.add_argument("--device", default="auto", help="auto, cpu, or cuda:0")
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="safe local check: one run and two epochs; search uses one candidate",
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run the deep-learning experiments used in the thesis."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    search = commands.add_parser("search")
    add_experiment_arguments(search)
    add_execution_arguments(search)

    select = commands.add_parser("select")
    add_experiment_arguments(select)
    select.add_argument("--out-dir", type=Path, default=RESULTS_DIR)

    run = commands.add_parser("run")
    add_experiment_arguments(run)
    add_execution_arguments(run)

    reproduce = commands.add_parser("reproduce")
    add_execution_arguments(reproduce)

    args = parser.parse_args()
    if not args.out_dir.is_absolute():
        args.out_dir = (REPO_DIR / args.out_dir).resolve()
    return args
