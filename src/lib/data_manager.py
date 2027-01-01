"""
Training data on disk: a rolling window of .npz files, and an archive of the files that left it.
Training only reads the window.

Arrays per file, one row per position:
    history  uint64 (n, 8, 13)     packed positions, see agent/board.py
    state    int64  (n,)           packed side to move, castling, en passant, move number
    indices  uint16 (n, MAX_POLICY) policy indices of the legal moves, NO_MOVE padded
    visits   uint16 (n, MAX_POLICY) search visits of those moves
    outcome  int8   (n,)           +1 / 0 / -1 for the player to move
    full     bool   (n,)           the visits come from a full search and are a policy target
    q        float16 (n,)          search value of the best move for the player to move
Files written before playout cap randomization have neither: they read as full, with q NaN.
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
FIELDS = ('history', 'state', 'indices', 'visits', 'outcome', 'full', 'q')


class DataManager:

    def __init__(self, config):
        self.config = config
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
            arrays = {field: data[field] for field in FIELDS if field in data}
        count = len(arrays['outcome'])
        arrays.setdefault('full', np.ones(count, dtype=bool))
        arrays.setdefault('q', np.full(count, np.nan, dtype=np.float16))
        return arrays

    def get_archived_files(self):
        """Files that left the training window, oldest first"""
        return sorted(glob.glob(os.path.join(self.resource.play_archive_dir, "play_*.npz")))

    def get_archived_datapoints(self):
        return sum(self.count_positions(f) for f in self.get_archived_files())

    def _surplus(self, files, limit):
        """The oldest files that can go while at least `limit` positions remain"""
        total = sum(self.count_positions(f) for f in files)
        surplus = []
        for path in files:
            total -= self.count_positions(path)
            if total < limit:
                break
            surplus.append(path)
        return surplus

    def archive_old_files(self):
        """
        Move the oldest files that are no longer needed to fill the training window to the
        archive, and delete the oldest archived files once the archive is full.
        """
        archive_dir = self.resource.play_archive_dir
        os.makedirs(archive_dir, exist_ok=True)
        moved = self._surplus(self.get_files(), self.max_positions)
        for path in moved:
            os.replace(path, os.path.join(archive_dir, os.path.basename(path)))
        deleted = self._surplus(self.get_archived_files(), self.config.trainer.archive_size)
        for path in deleted:
            os.remove(path)
        if moved or deleted:
            logger.info(f"Archived {len(moved)} data files and deleted {len(deleted)}, "
                        f"{self.get_total_datapoints():,} positions in the window, "
                        f"{self.get_archived_datapoints():,} in the archive")
        return len(moved), len(deleted)
