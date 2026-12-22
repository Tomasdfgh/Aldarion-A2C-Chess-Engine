"""
Is the network too small? Trains two fresh networks of different sizes on the same saved
self-play games and compares their loss on the newest games, which neither trains on.

    python scripts/compare_network_sizes.py --minutes 150

Uses the newest positions of data/training_archive for training and the training window
(data/training_data) for validation, so stop self-play first: it moves files between them.
Each network trains in its own thread on its own GPU, with the settings of the live trainer.
Progress goes to logs/network_sizes.log, the final weights to data/models/size_test/.
"""
import argparse
import glob
import logging
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.agent.model import ChessNet, network_from_state_dict  # noqa: E402
from src.config import Config  # noqa: E402
from src.lib.data_manager import FIELDS, DataManager  # noqa: E402
from src.worker.training_worker import compute_loss  # noqa: E402

logger = logging.getLogger('sizes')


def load(paths, limit=None):
    """Read files with a few threads into one set of arrays, newest positions last"""
    count = sum(DataManager.count_positions(p) for p in paths)
    first = DataManager.read(paths[0])
    arrays = {f: np.empty((count,) + a.shape[1:], a.dtype) for f, a in first.items()}
    starts = np.concatenate([[0], np.cumsum([DataManager.count_positions(p) for p in paths])])

    def read(i):
        data = DataManager.read(paths[i])
        for f in FIELDS:
            arrays[f][starts[i]:starts[i + 1]] = data[f]

    with ThreadPoolExecutor(6) as pool:
        list(pool.map(read, range(len(paths))))
    return arrays


@torch.no_grad()
def validate(net, val, device, batch=4096):
    net.eval()
    totals = np.zeros(2)
    count = len(val['outcome'])
    for start in range(0, count, batch):
        part = {f: a[start:start + batch] for f, a in val.items()}
        policy, value = compute_loss(net, part, device)
        totals += np.array([policy.item(), value.item()]) * len(part['outcome'])
    return totals / count


def train(name, blocks, filters, device, data, val, args, tr, results):
    torch.manual_seed(0)
    net = ChessNet(blocks, filters).to(device, memory_format=torch.channels_last)
    average = ChessNet(blocks, filters).to(device, memory_format=torch.channels_last).eval()
    average.load_state_dict(net.state_dict())
    optimizer = torch.optim.SGD(net.parameters(), lr=tr.lr, nesterov=True,
                                momentum=tr.momentum, weight_decay=tr.weight_decay)
    rng = np.random.default_rng(1)
    size = len(data['outcome'])
    parameters = sum(p.numel() for p in net.parameters())
    logger.info(f"{name}: {blocks} blocks x {filters} filters, {parameters / 1e6:.1f}M weights, {device}")
    start, step = time.time(), 0
    while step < args.steps and time.time() - start < args.minutes * 60:
        net.train()
        for group in optimizer.param_groups:
            group['lr'] = tr.lr * min(1.0, (step + 1) / tr.warmup_steps)
        rows = np.sort(rng.integers(0, size, tr.batch_size))
        batch = {f: a[rows] for f, a in data.items()}
        policy, value = compute_loss(net, batch, device)
        optimizer.zero_grad(set_to_none=True)
        (tr.loss_weights[0] * policy + tr.loss_weights[1] * value).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 10)
        optimizer.step()
        step += 1
        with torch.no_grad():
            decay = min(tr.ema_decay, step / (step + 10))
            for a, c in zip(average.state_dict().values(), net.state_dict().values()):
                a.lerp_(c, 1 - decay) if a.dtype.is_floating_point else a.copy_(c)
        if step % args.eval_every == 0:
            p, v = validate(average, val, device)
            minutes = (time.time() - start) / 60
            results[name].append((step, minutes, p, v))
            logger.info(f"{name} step {step:6d} {minutes:6.1f} min  validation policy {p:.4f} value {v:.4f}")
    os.makedirs(args.out, exist_ok=True)
    torch.save(average.state_dict(), os.path.join(args.out, f"{name}_{blocks}x{filters}.pth"))
    logger.info(f"{name} done after {step} steps")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--positions', type=int, default=24_000_000, help="newest archived positions to train on")
    parser.add_argument('--validation', type=int, default=200_000, help="newest window positions to validate on")
    parser.add_argument('--minutes', type=float, default=150, help="training time per network")
    parser.add_argument('--steps', type=int, default=10**9)
    parser.add_argument('--eval-every', type=int, default=1000)
    parser.add_argument('--small', default='10x128')
    parser.add_argument('--big', default='15x192')
    args = parser.parse_args()

    config = Config()
    tr = config.trainer
    os.makedirs(config.resource.log_dir, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s', handlers=[
        logging.StreamHandler(), logging.FileHandler(os.path.join(config.resource.log_dir, 'network_sizes.log'))])
    args.out = os.path.join(config.resource.model_dir, 'size_test')

    manager = DataManager(config)
    window = manager.get_files()
    archive = manager.get_archived_files()
    val_files, total = [], 0
    for path in reversed(window):
        if total >= args.validation:
            break
        val_files.insert(0, path)
        total += DataManager.count_positions(path)
    train_files, total = [], 0
    for path in reversed(archive):
        if total >= args.positions:
            break
        train_files.insert(0, path)
        total += DataManager.count_positions(path)
    started = time.time()
    val = load(val_files)
    data = load(train_files)
    logger.info(f"Loaded {len(data['outcome']):,} training positions from {len(train_files)} archive files "
                f"({os.path.basename(train_files[0])[5:20]} to {os.path.basename(train_files[-1])[5:20]}) and "
                f"{len(val['outcome']):,} validation positions in {time.time() - started:.0f} s")

    live = torch.load(config.resource.trainer_state_path, map_location='cpu', weights_only=True)
    reference = network_from_state_dict(live['average']).to('cuda:0', memory_format=torch.channels_last)
    p, v = validate(reference, val, torch.device('cuda:0'))
    logger.info(f"Live network at step {live['step']}: validation policy {p:.4f} value {v:.4f}")
    del reference

    results = {'small': [], 'big': []}
    threads = []
    for name, spec, device in (('small', args.small, 'cuda:0'), ('big', args.big, 'cuda:1')):
        blocks, filters = map(int, spec.split('x'))
        threads.append(threading.Thread(target=train, args=(
            name, blocks, filters, torch.device(device), data, val, args, tr, results)))
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    logger.info("Validation loss at equal steps (step: small vs big policy, small vs big value):")
    big = {r[0]: r for r in results['big']}
    for step, _, p, v in results['small']:
        if step in big:
            logger.info(f"  {step:6d}: policy {p:.4f} vs {big[step][2]:.4f}, value {v:.4f} vs {big[step][3]:.4f}")


if __name__ == '__main__':
    main()
