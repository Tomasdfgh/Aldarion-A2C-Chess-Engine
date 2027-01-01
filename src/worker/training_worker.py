"""
Training worker: keeps training one network on the latest self-play games and regularly
saves a candidate for the evaluation worker.

Training continues from its own latest weights whether or not a candidate is promoted.
Improvements too small for the evaluation to detect therefore add up instead of being
thrown away with every rejection.
"""
import logging
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from src.agent.board import decode_planes
from src.agent.model import network_from_state_dict
from src.lib.data_manager import FIELDS, MAX_POLICY, NO_MOVE, DataManager
from src.lib.model_manager import ModelManager, atomic_save

logger = logging.getLogger(__name__)


class ReplayBuffer:
    """Ring buffer holding the most recent positions in memory"""

    def __init__(self, capacity):
        self.capacity = capacity
        self.arrays = {
            'history': np.empty((capacity, 8, 13), dtype=np.uint64),
            'state': np.empty(capacity, dtype=np.int64),
            'indices': np.empty((capacity, MAX_POLICY), dtype=np.uint16),
            'visits': np.empty((capacity, MAX_POLICY), dtype=np.uint16),
            'outcome': np.empty(capacity, dtype=np.int8),
            'full': np.empty(capacity, dtype=bool),
            'q': np.empty(capacity, dtype=np.float16),
        }
        self.size = 0
        self.next = 0

    def add(self, data):
        count = len(data['outcome'])
        slots = (self.next + np.arange(count)) % self.capacity
        for field in FIELDS:
            self.arrays[field][slots] = data[field]
        self.next = (self.next + count) % self.capacity
        self.size = min(self.size + count, self.capacity)

    def sample(self, rng, batch_size, window):
        """Uniform sample of the latest `window` positions"""
        age = rng.integers(1, min(window, self.size) + 1, batch_size)
        rows = (self.next - age) % self.capacity
        return {field: array[rows] for field, array in self.arrays.items()}


def to_device(batch, device):
    tensors = []
    for field in FIELDS:
        array = batch[field]
        if array.dtype == np.uint64:
            array = array.view(np.int64)
        elif array.dtype == np.uint16:
            array = array.astype(np.int32)
        elif array.dtype == np.float16:
            array = array.astype(np.float32)
        tensor = torch.from_numpy(np.ascontiguousarray(array))
        if device.type == 'cuda':
            tensor = tensor.pin_memory()
        tensors.append(tensor.to(device, non_blocking=True))
    return tensors


def compute_loss(net, batch, device, q_weight=0.0):
    """
    AlphaZero loss: cross-entropy between the search visits and the policy over the legal
    moves, and mean squared error between the value and its target. The policy loss only
    counts positions from a full search. The value target is the game result, blended with
    the search value by `q_weight` where a full search gave one.
    """
    history, state, indices, visits, outcome, full, q = to_device(batch, device)
    planes = decode_planes(history, state).to(memory_format=torch.channels_last)
    with torch.autocast(device.type, dtype=torch.bfloat16):
        logits, value = net(planes)

    illegal = indices == NO_MOVE
    logits = logits.float().gather(1, indices.long().masked_fill(illegal, 0))
    log_probs = logits.masked_fill(illegal, -1e9).log_softmax(dim=1)
    target = visits.float() / visits.sum(dim=1, keepdim=True).clamp(min=1)
    weight = full.float()
    policy_loss = -((target * log_probs).sum(dim=1) * weight).sum() / weight.sum().clamp(min=1)

    value_target = outcome.float()
    if q_weight:
        blend = full & ~q.isnan()
        value_target = torch.where(blend, (1 - q_weight) * value_target + q_weight * q, value_target)
    value_loss = F.mse_loss(value.float().squeeze(1), value_target)
    return policy_loss, value_loss


class Trainer:

    def __init__(self, config):
        self.config = config
        self.tr = config.trainer
        self.models = ModelManager(config)
        self.data = DataManager(config)
        self.device = torch.device(self.tr.device if torch.cuda.is_available() else 'cpu')
        self.rng = np.random.default_rng()

        self.step = 0
        self.positions_seen = 0     # ever, including those that left the buffer
        self.budget = 0.0           # training steps that the received data allows
        self.last_file = ''
        saved = None
        if os.path.exists(self.config.resource.trainer_state_path):
            saved = torch.load(self.config.resource.trainer_state_path, map_location='cpu',
                               weights_only=True)
            self.net = network_from_state_dict(saved['net'])
            self.average = network_from_state_dict(saved['average'])
            self.step = saved['step']
            self.positions_seen = saved['positions_seen']
            self.budget = saved['budget']
            self.last_file = saved['last_file']
            logger.info(f"Resuming at step {self.step}")
        else:
            self.net = self.models.load_best_model()
            self.average = self.models.load_best_model()

        self.net = self.net.to(self.device, memory_format=torch.channels_last)
        self.average = self.average.to(self.device, memory_format=torch.channels_last).eval()
        self.optimizer = torch.optim.SGD(self.net.parameters(), lr=self.tr.lr, nesterov=True,
                                         momentum=self.tr.momentum,
                                         weight_decay=self.tr.weight_decay)
        if saved:
            self.optimizer.load_state_dict(saved['optimizer'])

        self.buffer = ReplayBuffer(self.tr.dataset_size)
        self.loaded = set()
        self.losses = []
        self.unseen_losses = []     # per file, measured before training on it

    def load_new_data(self):
        """Read new files into the buffer and return how many unseen positions they had"""
        files = self.data.get_files()
        self.loaded &= set(files)
        unseen, sample = 0, None
        for path in files:
            if path in self.loaded:
                continue
            try:
                data = self.data.read(path)
            except FileNotFoundError:       # removed by the self-play worker meanwhile
                continue
            self.buffer.add(data)
            self.loaded.add(path)
            if os.path.basename(path) > self.last_file:
                self.last_file = os.path.basename(path)
            elif self.positions_seen:
                continue                    # already counted before a restart
            unseen += len(data['outcome'])
            sample = data
        self.positions_seen += unseen
        self.budget += unseen * self.tr.samples_per_position / self.tr.batch_size
        if sample is not None and self.step:
            self.validate(sample)
        return unseen

    @torch.no_grad()
    def validate(self, data):
        """Loss on games the network was not trained on yet, to notice overfitting"""
        batch = {field: array[:4096] for field, array in data.items()}
        # Against the game result only. Not comparable with steps before 462000: resigning ended
        # the easy, already decided part of the games, so the unseen games themselves are harder.
        policy, value = compute_loss(self.average, batch, self.device)
        # What always guessing the average result would score. The value head is only useful
        # if it does better than this.
        guess = float(np.var(batch['outcome'].astype(np.float64)))
        self.unseen_losses.append((policy.item(), value.item(), guess))

    def train_step(self):
        self.net.train()
        for group in self.optimizer.param_groups:
            group['lr'] = self.tr.lr * min(1.0, (self.step + 1) / self.tr.warmup_steps)
        window = max(self.tr.min_window, int(self.positions_seen * self.tr.window_fraction))
        batch = self.buffer.sample(self.rng, self.tr.batch_size, window)
        policy_loss, value_loss = compute_loss(self.net, batch, self.device, self.tr.value_q_weight)
        loss = self.tr.loss_weights[0] * policy_loss + self.tr.loss_weights[1] * value_loss
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), 10)
        self.optimizer.step()
        self.step += 1
        self.budget -= 1
        self.losses.append(torch.stack([policy_loss.detach(), value_loss.detach()]))
        self.update_average()

    @torch.no_grad()
    def update_average(self):
        decay = min(self.tr.ema_decay, self.step / (self.step + 10))
        for average, current in zip(self.average.state_dict().values(),
                                    self.net.state_dict().values()):
            if average.dtype.is_floating_point:
                average.lerp_(current, 1 - decay)
            else:
                average.copy_(current)

    def save(self):
        """Save a candidate and everything needed to resume"""
        policy, value = torch.stack(self.losses).mean(dim=0).tolist()
        if not np.isfinite(policy + value):
            raise FloatingPointError(f"Training diverged: policy loss {policy}, value loss {value}")
        unseen = np.mean(self.unseen_losses or [[float('nan')] * 3], axis=0)
        self.losses, self.unseen_losses = [], []
        path = self.models.save_candidate(self.average.state_dict(), self.step)
        atomic_save({
            'net': self.net.state_dict(), 'average': self.average.state_dict(),
            'optimizer': self.optimizer.state_dict(), 'step': self.step,
            'positions_seen': self.positions_seen, 'budget': self.budget,
            'last_file': self.last_file,
        }, self.config.resource.trainer_state_path)
        logger.info(f"Step {self.step}: policy loss {policy:.4f}, value loss {value:.4f} "
                    f"(unseen games: {unseen[0]:.4f}, {unseen[1]:.4f}), guessing {unseen[2]:.4f}, "
                    f"{self.positions_seen:,} positions seen. Saved {os.path.basename(path)}")


def start_training_worker(config):
    models = ModelManager(config)
    while not models.has_best_model():
        logger.info("Waiting for an initial best model")
        time.sleep(10)

    trainer = Trainer(config)
    logger.info(f"Training on {trainer.device} with batch size {config.trainer.batch_size}")
    last_wait_message = 0
    try:
        while True:
            trainer.load_new_data()
            if trainer.buffer.size < config.trainer.min_data_size_to_learn or trainer.budget < 20:
                if time.time() - last_wait_message > 600:
                    last_wait_message = time.time()
                    logger.info(f"Waiting for self-play data ({trainer.buffer.size:,} positions loaded)")
                time.sleep(5)
                continue
            for _ in range(min(100, int(trainer.budget))):
                trainer.train_step()
                if trainer.step % config.trainer.steps_per_candidate == 0:
                    trainer.save()
    except KeyboardInterrupt:
        logger.info("Training worker stopped by user")
