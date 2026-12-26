"""
Trains a larger network from scratch on the saved self-play games, so it can take over from
the live one without starting self-play from zero.

    python scripts/train_bigger_network.py --network 15x192 --steps 150000

Trains on the newest positions of the archive and the training window, minus the newest
--validation positions, which it scores on. The learning rate is --lr until --drop of the steps,
then a tenth of it. The running average of the weights is checkpointed every --save-every
steps to data/models/bigger/, along with a state the live trainer can resume from
(bigger/state.pth: weights, average and optimizer; step and data counters come from the live
trainer at handover). Progress goes to logs/bigger_network.log.

Self-play and evaluation can keep running. Stop the live trainer first if memory is short:
each million positions takes about 1.4 GB.
"""
import argparse
import logging
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.compare_network_sizes import load, validate  # noqa: E402
from scripts.compare_windows import newest_files  # noqa: E402
from src.agent.model import ChessNet, network_from_state_dict  # noqa: E402
from src.config import Config  # noqa: E402
from src.lib.data_manager import DataManager  # noqa: E402
from src.worker.training_worker import compute_loss  # noqa: E402

logger = logging.getLogger('sizes')     # the logger of the shared training code


def atomic_save(obj, path):
    torch.save(obj, path + '.tmp')
    os.replace(path + '.tmp', path)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--network', default='15x192', help="blocks x filters")
    parser.add_argument('--positions', type=int, default=40_000_000, help="newest positions to train on")
    parser.add_argument('--validation', type=int, default=200_000, help="newest positions to validate on")
    parser.add_argument('--steps', type=int, default=150_000)
    parser.add_argument('--lr', type=float, default=0.02)
    parser.add_argument('--drop', type=float, default=0.7, help="share of the steps before the lr drops 10x")
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--eval-every', type=int, default=2000)
    parser.add_argument('--save-every', type=int, default=10000)
    args = parser.parse_args()

    config = Config()
    tr = config.trainer
    os.makedirs(config.resource.log_dir, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s', handlers=[
        logging.StreamHandler(), logging.FileHandler(os.path.join(config.resource.log_dir, 'bigger_network.log'))])
    out = os.path.join(config.resource.model_dir, 'bigger')
    os.makedirs(out, exist_ok=True)
    device = torch.device(args.device)

    manager = DataManager(config)
    files = manager.get_archived_files() + manager.get_files()     # oldest first
    val_files = newest_files(files, args.validation)
    train_files = newest_files(files[:len(files) - len(val_files)], args.positions)
    started = time.time()
    val = load(val_files)
    data = load(train_files)
    size = len(data['outcome'])
    logger.info(f"Loaded {size:,} training positions from {len(train_files)} files "
                f"({os.path.basename(train_files[0])[5:20]} to {os.path.basename(train_files[-1])[5:20]}) "
                f"and {len(val['outcome']):,} validation positions in {time.time() - started:.0f} s")

    live = torch.load(config.resource.trainer_state_path, map_location='cpu', weights_only=True)
    reference = network_from_state_dict(live['average']).to(device, memory_format=torch.channels_last)
    p, v = validate(reference, val, device)
    logger.info(f"Live network at step {live['step']}: validation policy {p:.4f} value {v:.4f}")
    del reference, live

    blocks, filters = map(int, args.network.split('x'))
    torch.manual_seed(0)
    net = ChessNet(blocks, filters).to(device, memory_format=torch.channels_last)
    average = ChessNet(blocks, filters).to(device, memory_format=torch.channels_last).eval()
    average.load_state_dict(net.state_dict())
    optimizer = torch.optim.SGD(net.parameters(), lr=args.lr, nesterov=True,
                                momentum=tr.momentum, weight_decay=tr.weight_decay)
    step = 0
    state_path = os.path.join(out, 'state.pth')
    if os.path.exists(state_path):
        saved = torch.load(state_path, map_location='cpu', weights_only=True)
        net.load_state_dict(saved['net'])
        average.load_state_dict(saved['average'])
        optimizer.load_state_dict(saved['optimizer'])
        step = saved['step']
        logger.info(f"Resuming at step {step}")
    parameters = sum(p.numel() for p in net.parameters())
    logger.info(f"{blocks} blocks x {filters} filters, {parameters / 1e6:.1f}M weights, {device}, "
                f"lr {args.lr} until step {int(args.steps * args.drop)}, then {args.lr / 10}")

    rng = np.random.default_rng(step)
    start, start_step = time.time(), step
    while step < args.steps:
        net.train()
        lr = args.lr if step < args.steps * args.drop else args.lr / 10
        for group in optimizer.param_groups:
            group['lr'] = lr * min(1.0, (step + 1) / tr.warmup_steps)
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
            rate = (step - start_step) / (time.time() - start) * 3600
            logger.info(f"step {step:6d}  lr {lr:g}  validation policy {p:.4f} value {v:.4f}  ({rate:,.0f} steps/h)")
        if step % args.save_every == 0 or step == args.steps:
            torch.save(average.state_dict(), os.path.join(out, f"{args.network}_step{step:06d}.pth"))
            atomic_save({'net': net.state_dict(), 'average': average.state_dict(),
                         'optimizer': optimizer.state_dict(), 'step': step}, state_path)
            logger.info(f"Saved {args.network}_step{step:06d}.pth")
    logger.info(f"Done after {step} steps")


if __name__ == '__main__':
    main()
