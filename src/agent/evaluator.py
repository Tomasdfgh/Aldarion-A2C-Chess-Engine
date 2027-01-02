"""Batched network evaluation of search leaves on one GPU (or the CPU)."""
import numpy as np
import torch

from .board import HISTORY_STEPS, RECORD_SIZE, decode_planes
from .model import load_network

MAX_MOVES = 218     # the most legal moves any chess position has


class Evaluator:
    def __init__(self, weight_path, device, compiled=False):
        """`compiled` uses torch.compile. Only for batches that always have the same size."""
        self.device = torch.device(device)
        self.cuda = self.device.type == 'cuda'
        self.compiled = compiled and self.cuda
        self.load(weight_path)

    def load(self, weight_path):
        net = load_network(weight_path).fuse_for_inference().to(self.device)
        if self.cuda:
            net = net.half()
        net = net.to(memory_format=torch.channels_last)
        # The first batch after this takes about 10 seconds longer, also after every promotion
        self.net = torch.compile(net) if self.compiled else net

    @torch.inference_mode()
    def submit(self, trees):
        """Start evaluating the pending leaf of every tree. Does not block on the GPU."""
        count = len(trees)
        history = np.zeros((count, HISTORY_STEPS, RECORD_SIZE), dtype=np.uint64)
        state = np.empty(count, dtype=np.int64)
        lengths = [len(t.leaf.moves) for t in trees]
        indices = np.full((count, max(lengths)), -1, dtype=np.int64)
        for row, tree in enumerate(trees):
            tree.write_leaf(history[row])
            state[row] = tree.leaf.state
            indices[row, :lengths[row]] = tree.leaf.indices

        history = self._upload(history.view(np.int64))
        state = self._upload(state)
        indices = self._upload(indices)

        planes = decode_planes(history, state).to(memory_format=torch.channels_last)
        logits, value = self.net(planes.half() if self.cuda else planes)
        logits = logits.float().gather(1, indices.clamp(min=0))
        priors = logits.masked_fill(indices < 0, -float('inf')).softmax(dim=1)
        output = torch.cat([value.float(), priors], dim=1)

        event = None
        if self.cuda:
            host = torch.empty(output.shape, dtype=output.dtype, pin_memory=True)
            host.copy_(output, non_blocking=True)
            # A blocking event sleeps instead of spinning, leaving the core to others
            event = torch.cuda.Event(blocking=True)
            # Without an explicit stream this would record on the default GPU, not on ours
            event.record(torch.cuda.current_stream(self.device))
            output = host
        return trees, lengths, output, event

    @staticmethod
    def collect(pending):
        """Wait for a submitted batch and feed the results back into the trees."""
        trees, lengths, output, event = pending
        if event is not None:
            event.synchronize()
        output = output.numpy()
        if not np.isfinite(output).all():
            raise FloatingPointError('The network produced NaN or infinite outputs')
        values = output[:, 0].tolist()
        for row, tree in enumerate(trees):
            tree.apply_evaluation(output[row, 1:lengths[row] + 1].copy(), values[row])

    def _upload(self, array):
        tensor = torch.from_numpy(array)
        if self.cuda:
            tensor = tensor.pin_memory().to(self.device, non_blocking=True)
        return tensor
