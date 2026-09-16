"""Run the deep-learning experiments used in the thesis."""

import logging
import os

import torch
from torch_geometric import seed_everything

from graphgym.config import (
    assert_cfg,
    cfg,
    dump_cfg,
    set_cfg,
    set_out_dir,
    set_run_dir,
)
from graphgym.loader_pyg import create_loader
from graphgym.logger import create_logger, setup_printing
from graphgym.model_builder_pyg import create_model
from graphgym.optimizer import create_optimizer, create_scheduler
from graphgym.register import train_dict
from graphgym.train_pyg import train
from graphgym.utils.agg_runs import agg_runs
from graphgym.utils.comp_budget import params_count
from graphgym.utils.device import auto_select_device

import graphgym.contrib  # Register thesis loaders, encoders, and networks.

from experiment_config import experiment_jobs, parse_args, save_config, select_best


RUN_DIR = os.path.dirname(os.path.abspath(__file__))


def load_experiment(experiment):
    """Load one resolved experiment into GraphGym's global configuration."""
    cfg.clear()
    set_cfg(cfg)
    cfg.merge_from_other_cfg(experiment.config)
    assert_cfg(cfg)
    set_out_dir(cfg.out_dir, experiment.name + ".yaml")


def run_experiment(experiment):
    """Run one configuration using GraphGym's standard training lifecycle."""
    save_config(experiment.config, experiment.config_path)
    load_experiment(experiment)

    torch.set_num_threads(cfg.num_threads)
    dump_cfg(cfg)

    for _ in range(experiment.repeat):
        cfg.seed += 1
        set_run_dir(cfg.out_dir)
        setup_printing()
        seed_everything(cfg.seed)
        auto_select_device()

        loaders = create_loader()
        loggers = create_logger()
        model = create_model()
        optimizer = create_optimizer(model.parameters())
        scheduler = create_scheduler(optimizer)

        logging.info(model)
        logging.info(cfg)
        cfg.params = params_count(model)
        logging.info("Num parameters: %s", cfg.params)

        if cfg.train.mode == "standard":
            train(loggers, loaders, model, optimizer, scheduler)
        else:
            train_dict[cfg.train.mode](
                loggers, loaders, model, optimizer, scheduler
            )

    agg_runs(cfg.out_dir, cfg.metric_best)


def main():
    args = parse_args()
    if args.command == "select":
        select_best(args)
        return

    if args.smoke_test:
        print("Smoke test: one configuration, one repeat, two epochs.")
    jobs = list(experiment_jobs(args))
    repeat = jobs[0].repeat if jobs else 0
    print("{} configurations x {} repeats".format(len(jobs), repeat))

    # Preserve GraphGym's established relative dataset paths on every OS.
    os.chdir(RUN_DIR)
    for experiment in jobs:
        print("Running: {}".format(experiment.label), flush=True)
        if not args.dry_run:
            run_experiment(experiment)


if __name__ == "__main__":
    main()
