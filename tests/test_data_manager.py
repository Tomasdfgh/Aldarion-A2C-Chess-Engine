"""Run with: python -m unittest discover tests"""
import os
import tempfile
import unittest

import numpy as np

from src.config import Config
from src.lib.data_manager import MAX_POLICY, DataManager


def positions(count, outcome):
    return {'history': np.zeros((count, 8, 13), dtype=np.uint64),
            'state': np.zeros(count, dtype=np.int64),
            'indices': np.zeros((count, MAX_POLICY), dtype=np.uint16),
            'visits': np.zeros((count, MAX_POLICY), dtype=np.uint16),
            'outcome': np.full(count, outcome, dtype=np.int8)}


class ArchiveTest(unittest.TestCase):

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        config = Config(directory.name)
        config.trainer.dataset_size = 30
        config.trainer.archive_size = 40
        self.data = DataManager(config)

    def write(self, *outcomes):
        return [os.path.basename(self.data.write(positions(10, o), 0)) for o in outcomes]

    def names(self):
        return ([os.path.basename(f) for f in self.data.get_archived_files()],
                [os.path.basename(f) for f in self.data.get_files()])

    def test_nothing_moves_until_the_window_is_full(self):
        files = self.write(0, 0, 0)
        self.assertEqual(self.data.archive_old_files(), (0, 0))
        self.assertEqual(self.names(), ([], files))

    def test_oldest_files_move_to_the_archive_unchanged(self):
        files = self.write(1, 0, 0, 0, 0)
        self.assertEqual(self.data.archive_old_files(), (2, 0))
        self.assertEqual(self.names(), (files[:2], files[2:]))
        moved = self.data.read(self.data.get_archived_files()[0])
        self.assertEqual(moved['outcome'].tolist(), [1] * 10)

    def test_files_without_search_fields_read_as_full_searches(self):
        data = self.data.read(self.data.write(positions(10, 1), 0))
        self.assertTrue(data['full'].all())
        self.assertTrue(np.isnan(data['q'].astype(np.float32)).all())

    def test_a_full_archive_loses_its_oldest_files(self):
        files = self.write(*[0] * 9)
        self.assertEqual(self.data.archive_old_files(), (6, 2))
        self.assertEqual(self.names(), (files[2:6], files[6:]))
        self.assertEqual(self.data.get_archived_datapoints(), 40)


if __name__ == '__main__':
    unittest.main()
