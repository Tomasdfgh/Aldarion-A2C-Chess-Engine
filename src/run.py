#!/usr/bin/env python3
"""
Main entry point for Aldarion. Run from the project directory: python -m src.run <command>
"""
import argparse
import logging
import os

from src.config import Config
from src.lib.data_manager import DataManager
from src.lib.model_manager import ModelManager


def setup_logging(worker_type, config):
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
        handlers=[logging.StreamHandler(),
                  logging.FileHandler(os.path.join(config.resource.log_dir, f"{worker_type}.log"))],
    )


def show_status(config):
    models = ModelManager(config)
    data = DataManager(config)
    champions = models.get_champions()
    if models.has_best_model():
        print(f"Best model:    generation {len(champions) - 1}")
    else:
        print("Best model:    none yet, run: python -m src.run init")
    print(f"Candidates:    {len(models.get_candidates())} waiting")
    print(f"Training data: {data.get_total_datapoints():,} positions in {len(data.get_files())} files")
    print(f"Archive:       {data.get_archived_datapoints():,} older positions")
    print(f"Logs:          {config.resource.log_dir}")


def main():
    parser = argparse.ArgumentParser(description="Aldarion chess engine")
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('init', help="create a random initial model")
    commands.add_parser('status', help="show models and training data")
    commands.add_parser('self', help="self-play worker")
    commands.add_parser('opt', help="training worker")
    commands.add_parser('eval', help="evaluation worker")
    tournament = commands.add_parser('tournament', help="rate past champions against each other "
                                                        "and fixed reference opponents")
    tournament.add_argument('--champions', type=int, default=6)
    tournament.add_argument('--games', type=int, default=100, help="games per pairing")
    args = parser.parse_args()
    config = Config()

    if args.command == 'init':
        ModelManager(config).create_initial_best_model()
        show_status(config)
    elif args.command == 'status':
        show_status(config)
    elif args.command == 'self':
        from src.worker.selfplay_worker import start_selfplay_worker
        setup_logging('selfplay', config)
        start_selfplay_worker(config)
    elif args.command == 'opt':
        from src.worker.training_worker import start_training_worker
        setup_logging('training', config)
        start_training_worker(config)
    elif args.command == 'eval':
        from src.worker.evaluation_worker import start_evaluation_worker
        setup_logging('evaluation', config)
        start_evaluation_worker(config)
    elif args.command == 'tournament':
        from src.tournament import run_tournament
        run_tournament(config, args.champions, args.games)


if __name__ == "__main__":
    main()
