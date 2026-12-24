"""Run with: python -m unittest discover tests"""
import os
import tempfile
import unittest
from unittest import mock

import chess
import torch

from src import uci
from src.agent.model import ChessNet


class UciTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.folder = tempfile.TemporaryDirectory()
        cls.weights = os.path.join(cls.folder.name, 'tiny.pth')
        torch.save(ChessNet(blocks=1, filters=8).state_dict(), cls.weights)

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def setUp(self):
        patch = mock.patch.object(uci, 'send')
        self.send = patch.start()
        self.addCleanup(patch.stop)
        self.engine = uci.Engine(self.weights)

    def sent(self):
        return [call.args[0] for call in self.send.call_args_list]

    def position(self, text):
        self.engine.set_position(uci.parse_position(text.split()))

    def test_tree_is_kept_while_the_game_goes_on(self):
        self.position('startpos moves e2e4')
        self.engine.search(nodes=50)
        tree = self.engine.tree
        self.position('startpos moves e2e4 e7e5 g1f3')
        self.assertIs(self.engine.tree, tree)
        self.assertEqual(tree.root.board.fen(), self.engine.board.fen())
        self.position('startpos moves d2d4')
        self.assertIsNot(self.engine.tree, tree)
        self.assertEqual(self.engine.tree.root.board.fen(), self.engine.board.fen())

    def test_moves_after_an_unclaimed_draw(self):
        shuffle = 'g1f3 g8f6 f3g1 f6g8 ' * 2
        self.position('startpos moves ' + shuffle)
        self.assertIn(self.engine.search(nodes=20), self.engine.board.legal_moves)
        self.position('startpos moves ' + shuffle + 'g1f3')
        self.assertIn(self.engine.search(nodes=20), self.engine.board.legal_moves)
        self.position('fen 4k3/8/8/8/8/8/8/R3K3 w - - 100 90')
        self.assertIn(self.engine.search(nodes=20), self.engine.board.legal_moves)

    def test_finds_mate_and_handles_finished_games(self):
        self.position('fen 6k1/5ppp/8/8/8/8/8/R3K3 w - - 0 1')
        self.assertEqual(self.engine.search(nodes=400), chess.Move.from_uci('a1a8'))
        self.position('startpos moves f2f3 e7e5 g2g4 d8h4')
        self.assertIsNone(self.engine.search(nodes=20))

    def test_batched_engine_searches_exactly_the_nodes_asked_for(self):
        engine = uci.Engine(self.weights, batch_size=16)
        engine.set_position(uci.parse_position('fen 6k1/5ppp/8/8/8/8/8/R3K3 w - - 0 1'.split()))
        self.assertEqual(engine.search(nodes=400), chess.Move.from_uci('a1a8'))
        self.assertEqual(engine.tree.root.visits, 400)
        engine.set_position(uci.parse_position('startpos moves e2e4'.split()))
        self.assertIn(engine.search(seconds=0.0), engine.board.legal_moves)

    def test_searches_even_without_time(self):
        self.engine.search(seconds=0.0)
        self.assertGreaterEqual(self.engine.tree.root.visits, uci.MIN_SIMULATIONS)

    def test_time_budget_never_exceeds_the_clock(self):
        for remaining in (0.0, 0.05, 1, 10, 180, 1800):
            for increment in (0, 2, 60):
                budget = uci.time_budget(remaining, increment, overhead=0.1)
                self.assertGreaterEqual(budget, 0)
                self.assertLessEqual(budget, remaining * uci.MAX_CLOCK_SHARE)

    def test_go_uses_the_clock_of_the_side_to_move(self):
        words = 'wtime 60000 btime 6000 winc 0 binc 0'.split()
        self.assertAlmostEqual(uci.parse_go(words, chess.WHITE, 0)['seconds'], 2.0)
        self.assertAlmostEqual(uci.parse_go(words, chess.BLACK, 0)['seconds'], 0.2)
        self.assertEqual(uci.parse_go(['infinite'], chess.WHITE, 0), {'infinite': True})

    def test_conversation_with_stop(self):
        uci.Uci('test', self.weights, 'cpu').run(
            ['uci', 'setoption name Move Overhead value 50', 'isready', 'position startpos',
             'go infinite', 'stop', 'quit'])
        sent = self.sent()
        self.assertIn('uciok', sent)
        self.assertIn('readyok', sent)
        self.assertEqual(sum(line.startswith('bestmove') for line in sent), 1)
        self.assertTrue(sent[-1].startswith('bestmove'))


if __name__ == '__main__':
    unittest.main()
