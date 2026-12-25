"""
Would a bigger training window help? Trains two fresh networks of the same size, one on the
newest 24 million saved positions and one on the newest 50 million, for the same time, and
compares their loss on the newest positions, which neither trains on.

    python scripts/compare_windows.py --minutes 150

Reads the training window and the archive together, so stop self-play first: it moves and
deletes files. The larger set is loaded once (about 1.4 KB per position) and the smaller one
is its newest part, so the two share memory. Stop the trainer too, it holds 24 million
positions itself. Each network trains in its own thread on its own GPU, with the settings
of the live trainer. Progress goes to logs/window_test.log, the weights to
data/models/window_test/.
"""
import argparse
import logging
import os
import sys
import threading
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.compare_network_sizes import load, train, validate  # noqa: E402
from src.agent.model import network_from_state_dict  # noqa: E402
from src.config import Config  # noqa: E402
from src.lib.data_manager import DataManager  # noqa: E402

logger = logging.getLogger('sizes')     # the logger of the shared training code


def newest_files(paths, positions):
    """The newest of `paths` (oldest first) that hold at least `positions` positions"""
    chosen, total = [], 0
    for path in reversed(paths):
        if total >= positions:
            break
        chosen.insert(0, path)
        total += DataManager.count_positions(path)
    return chosen


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--small-window', type=int, default=24_000_000)
    parser.add_argument('--big-window', type=int, default=50_000_000)
    parser.add_argument('--validation', type=int, default=200_000, help="newest positions to validate on")
    parser.add_argument('--network', default='10x128', help="blocks x filters of both networks")
    parser.add_argument('--minutes', type=float, default=150, help="training time per network")
    parser.add_argument('--steps', type=int, default=10**9)
    parser.add_argument('--eval-every', type=int, default=1000)
    args = parser.parse_args()

    config = Config()
    tr = config.trainer
    os.makedirs(config.resource.log_dir, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s', handlers=[
        logging.StreamHandler(), logging.FileHandler(os.path.join(config.resource.log_dir, 'window_test.log'))])
    args.out = os.path.join(config.resource.model_dir, 'window_test')

    manager = DataManager(config)
    files = manager.get_archived_files() + manager.get_files()     # oldest first
    val_files = newest_files(files, args.validation)
    train_files = newest_files(files[:len(files) - len(val_files)], args.big_window)
    started = time.time()
    val = load(val_files)
    data = load(train_files)
    total = len(data['outcome'])
    small = min(args.small_window, total)
    # The newest part of the same arrays, without a copy
    data_small = {f: a[total - small:] for f, a in data.items()}
    logger.info(f"Loaded {total:,} training positions from {len(train_files)} files "
                f"({os.path.basename(train_files[0])[5:20]} to {os.path.basename(train_files[-1])[5:20]}), "
                f"the small window is the newest {small:,}, and {len(val['outcome']):,} validation "
                f"positions in {time.time() - started:.0f} s")

    live = torch.load(config.resource.trainer_state_path, map_location='cpu', weights_only=True)
    reference = network_from_state_dict(live['average']).to('cuda:0', memory_format=torch.channels_last)
    p, v = validate(reference, val, torch.device('cuda:0'))
    logger.info(f"Live network at step {live['step']}: validation policy {p:.4f} value {v:.4f}")
    del reference

    blocks, filters = map(int, args.network.split('x'))
    names = [f"window_{small // 1_000_000}M", f"window_{total // 1_000_000}M"]
    results = {name: [] for name in names}
    threads = [threading.Thread(target=train, args=(name, blocks, filters, torch.device(device),
                                                    part, val, args, tr, results))
               for name, part, device in zip(names, (data_small, data), ('cuda:0', 'cuda:1'))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    logger.info(f"Validation loss at equal steps (step: {names[0]} vs {names[1]} policy, then value):")
    other = {r[0]: r for r in results[names[1]]}
    for step, _, p, v in results[names[0]]:
        if step in other:
            logger.info(f"  {step:6d}: policy {p:.4f} vs {other[step][2]:.4f}, value {v:.4f} vs {other[step][3]:.4f}")


if __name__ == '__main__':
    main()
