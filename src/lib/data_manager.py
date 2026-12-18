"""
Training data on disk: a rolling window of .npz files.

Arrays per file, one row per position:
    history  uint64 (n, 8, 13)     packed positions, see agent/board.py
    state    int64  (n,)           packed side to move, castling, en passant, move number
    indices  uint16 (n, MAX_POLICY) policy indices of the legal moves, NO_MOVE padded
    visits   uint16 (n, MAX_POLICY) search visits of those moves
    outcome  int8   (n,)           +1 / 0 / -1 for the player to move
"""
import glob
import logging
import os
import re
from datetime import datetime

import numpy as np

logger = logging.getLogger(__name__)

MAX_POLICY = 128        # positions with more legal moves keep the 128 most visited
NO_MOVE = 65535
FIELDS = ('history', 'state', 'indices', 'visits', 'outcome')


class DataManager:

    def __init__(self, config):
        self.resource = config.resource
        self.max_positions = config.trainer.dataset_size

    def get_files(self):
        """All data files, oldest first (file names start with a timestamp)"""
        return sorted(glob.glob(os.path.join(self.resource.play_data_dir, "play_*.npz")))

    @staticmethod
    def count_positions(path):
        return int(re.search(r'_n(\d+)\.npz$', path).group(1))

    def get_total_datapoints(self):
        return sum(self.count_positions(f) for f in self.get_files())

    def write(self, arrays, writer_id):
        """Write one file. It only appears under its final name once it is complete."""
        count = len(arrays['outcome'])
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S.%f")
        name = f"play_{timestamp}_p{writer_id:02d}_n{count}.npz"
        path = os.path.join(self.resource.play_data_dir, name)
        temporary = path + '.tmp'
        with open(temporary, 'wb') as f:
            np.savez_compressed(f, **arrays)
        os.replace(temporary, path)
        return path

    @staticmethod
    def read(path):
        with np.load(path, allow_pickle=False) as data:
            return {field: data[field] for field in FIELDS}

    def remove_old_files(self):
        """Delete the oldest files that are no longer needed to fill the window"""
        total = self.get_total_datapoints()
        removed = 0
        for path in self.get_files():
            count = self.count_positions(path)
            if total - count < self.max_positions:
                break
            os.remove(path)
            total -= count
            removed += 1
        if removed:
            logger.info(f"Removed {removed} old data files, {total:,} positions remain")
        return removed
