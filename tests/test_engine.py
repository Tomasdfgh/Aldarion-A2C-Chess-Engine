"""Run with: python -m unittest discover tests"""
import os
import random
import tempfile
import unittest

import chess
import numpy as np
import torch

from src.agent import board as br
from src.agent.evaluator import Evaluator
from src.agent.mcts import DRAW, MATE, Node, SearchTree, describe_result
from src.agent.model import ChessNet
from src.agent.openings import build_opening_position
from src.config import Config
from src.lib.model_manager import ModelManager
from src.training.match import STOCKFISH_PATH, _reference_move, play_match, summarize
from src.training.selfplay import SelfPlayGame
from src.worker.evaluation_worker import confirm
from src.worker.training_worker import compute_loss


def search(tree, simulations, value=0.0):
    """Search with a network that knows nothing"""
    while tree.next_leaf(simulations) is not None:
        count = len(tree.leaf.moves)
        tree.apply_evaluation(np.full(count, 1 / count, dtype=np.float32), value)


def fake_evaluation(node):
    """Priors and value that differ between positions but are always the same for one"""
    rng = np.random.default_rng(hash(node.key) % 2**32)
    priors = rng.dirichlet([1.0] * len(node.moves)).astype(np.float32)
    return priors, float(rng.uniform(-0.5, 0.5))


def batched_search(tree, simulations, batch_size):
    """Search like the UCI engine, several leaves per network call. Returns the batch sizes."""
    sizes = []
    while leaves := tree.next_leaves(simulations, batch_size):
        sizes.append(len(leaves))
        distinct = {id(pending.leaf) for pending in leaves}
        assert len(distinct) == len(leaves), "a leaf was returned twice in one batch"
        for pending in leaves:
            pending.apply_evaluation(*fake_evaluation(pending.leaf))
    return sizes


def expanded_nodes(node):
    if node is None or not node.expanded:
        return
    yield node
    for child in node.children:
        yield from expanded_nodes(child)


def play(moves, fen=None):
    board = chess.Board(fen) if fen else chess.Board()
    for move in moves.split():
        board.push_uci(move)
    return board


def root_planes(tree):
    history = torch.from_numpy(tree.root_history()[None].view(np.int64))
    return br.decode_planes(history, torch.tensor([tree.root.state]))[0]


class Encoding(unittest.TestCase):

    def test_policy_indices_are_unique_and_in_range(self):
        rng = random.Random(0)
        for _ in range(30):
            board = chess.Board()
            while not board.is_game_over() and board.ply() < 200:
                moves = list(board.legal_moves)
                indices = br.moves_to_indices(moves, board.turn)
                self.assertEqual(len(set(indices)), len(moves))
                self.assertTrue(all(0 <= i < br.POLICY_SIZE for i in indices))
                board.push(rng.choice(moves))

    def test_mirrored_positions_look_the_same(self):
        """White and black must see identical input and policy indices in mirrored games"""
        rng = random.Random(1)
        for _ in range(10):
            board = chess.Board()
            mirror = board.mirror()
            for _ in range(60):
                if board.is_game_over():
                    break
                a, b = SearchTree(board), SearchTree(mirror)
                pa, pb = root_planes(a), root_planes(b)
                # Color and move number differ by design, since black starts the mirrored game
                pa[117:], pb[117:] = 0, 0
                self.assertTrue(torch.equal(pa, pb))
                self.assertEqual(sorted(a.root.indices), sorted(b.root.indices))
                move = rng.choice(list(board.legal_moves))
                board.push(move)
                mirror.push(chess.Move(move.from_square ^ 56, move.to_square ^ 56, move.promotion))

    def test_history_keeps_one_perspective(self):
        planes = root_planes(SearchTree(play("e2e4 e7e5")))
        start, after_e4, now = planes[5 * 14], planes[6 * 14], planes[7 * 14]
        self.assertEqual(start[6].tolist(), [1] * 8)            # white's own pawns, each time
        self.assertEqual(after_e4[4].tolist(), [0, 0, 0, 0, 1, 0, 0, 0])
        self.assertTrue(torch.equal(after_e4, now))             # black's move changed nothing
        self.assertEqual(planes[7 * 14 + 6][3].tolist(), [0, 0, 0, 0, 1, 0, 0, 0])
        self.assertEqual(planes[:5 * 14].abs().sum(), 0)        # no history before the start

    def test_state_planes(self):
        tree = SearchTree(play("e2e4 a7a6 e4e5 d7d5"))
        self.assertEqual(root_planes(tree)[116].nonzero().tolist(), [[2, 3]])     # d6
        tree = SearchTree(chess.Board("r3k3/8/8/8/8/8/8/4K2R b Kq - 0 1"))
        self.assertEqual(root_planes(tree)[112:116, 0, 0].tolist(), [0, 1, 1, 0])

    def test_leaf_history_matches_root_history_after_playing(self):
        board = play("e2e4 e7e5 g1f3")
        tree = SearchTree(board)
        search(tree, 60)
        while tree.next_leaf(200) is not None:
            if len(tree.path) == 2:
                break
            count = len(tree.leaf.moves)
            tree.apply_evaluation(np.full(count, 1 / count, dtype=np.float32), 0.0)
        out = np.zeros((8, 13), dtype=np.uint64)
        tree.write_leaf(out)
        for node, i in tree.path:
            board.push(node.moves[i])
        self.assertTrue(np.array_equal(out, SearchTree(board).root_history()))


class Search(unittest.TestCase):

    def test_finds_mate_for_both_colors(self):
        white = chess.Board("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1")
        for board, expected in ((white, "a1a8"), (white.mirror(), "a8a1")):
            tree = SearchTree(board)
            search(tree, 400)
            choice = tree.choose_move()
            self.assertEqual(tree.root.moves[choice].uci(), expected)
            self.assertGreater(tree.root.Q[choice], 0.9)

    def test_avoids_being_mated(self):
        # Black threatens Ra1#; almost every quiet move loses at once
        tree = SearchTree(chess.Board("r5k1/8/8/8/8/8/5PPP/6K1 w - - 0 1"))
        search(tree, 3000)
        board = tree.root.board.copy()
        board.push(tree.root.moves[tree.choose_move()])
        for reply in list(board.legal_moves):
            board.push(reply)
            self.assertFalse(board.is_checkmate())
            board.pop()

    def test_threefold_repetition_is_seen_in_game_and_search(self):
        shuffle = "g1f3 g8f6 f3g1 f6g8 "
        tree = SearchTree(play(shuffle * 2))
        self.assertEqual(tree.root.terminal, DRAW)
        self.assertEqual(describe_result(tree.root, 8, 400), (0, 'threefold repetition'))
        tree = SearchTree(play(shuffle + "g1f3 g8f6 f3g1"))
        search(tree, 100)
        i = tree.root.moves.index(chess.Move.from_uci("f6g8"))
        self.assertEqual(tree.root.children[i].terminal, DRAW)
        self.assertEqual(root_planes(SearchTree(play(shuffle)))[7 * 14 + 12, 0, 0], torch.tensor(2 / 3))

    def test_terminal_nodes(self):
        self.assertEqual(Node(play("f2f3 e7e5 g2g4 d8h4"), 1).terminal, MATE)
        self.assertEqual(Node(chess.Board("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1"), 1).terminal, DRAW)
        self.assertEqual(Node(chess.Board("7k/8/6K1/8/8/8/8/8 b - - 0 1"), 1).terminal, DRAW)
        self.assertEqual(Node(chess.Board("7k/8/6K1/8/8/8/8/R7 b - - 100 90"), 1).terminal, DRAW)

    def test_batches_of_one_search_exactly_like_single_leaves(self):
        single, batched = SearchTree(), SearchTree()
        while single.next_leaf(300) is not None:
            single.apply_evaluation(*fake_evaluation(single.leaf))
        batched_search(batched, 300, 1)
        np.testing.assert_array_equal(single.root.N, batched.root.N)
        np.testing.assert_allclose(single.root.Q, batched.root.Q, atol=1e-6)

    def test_virtual_loss_is_removed_after_each_batch(self):
        tree = SearchTree(play("e2e4 e7e5 g1f3"))
        sizes = batched_search(tree, 2000, 32)
        self.assertEqual(tree.root.visits, 2000)                # never overshoots
        self.assertGreater(sum(sizes) / len(sizes), 16)         # batches really fill up
        for node in expanded_nodes(tree.root):
            self.assertEqual(node.N.sum(), node.visits)
            visited = node.N > 0
            np.testing.assert_allclose(node.Q[visited], node.W[visited] / node.N[visited],
                                       atol=1e-5)
            first_play = max(-1.0, node.value - tree.fpu_reduction)
            np.testing.assert_allclose(node.Q[~visited], first_play, atol=1e-6)

    def test_batched_search_finds_mate_and_avoids_being_mated(self):
        white = chess.Board("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1")
        for board, expected in ((white, "a1a8"), (white.mirror(), "a8a1")):
            tree = SearchTree(board)
            batched_search(tree, 400, 32)
            self.assertEqual(tree.root.moves[tree.choose_move()].uci(), expected)
        tree = SearchTree(chess.Board("r5k1/8/8/8/8/8/5PPP/6K1 w - - 0 1"))
        batched_search(tree, 3000, 32)
        board = tree.root.board.copy()
        board.push(tree.root.moves[tree.choose_move()])
        for reply in list(board.legal_moves):
            board.push(reply)
            self.assertFalse(board.is_checkmate())
            board.pop()

    def test_subtree_is_reused(self):
        tree = SearchTree()
        search(tree, 300)
        choice = tree.choose_move()
        child, visits = tree.root.children[choice], tree.root.N[choice]
        tree.advance(tree.root.moves[choice])
        self.assertIs(tree.root, child)
        self.assertEqual(tree.root.visits, visits - 1)      # the first visit expanded it


class Training(unittest.TestCase):

    def test_outcomes_are_from_the_movers_perspective(self):
        config = Config(tempfile.mkdtemp()).selfplay
        config.simulation_num_per_move = 60
        for fen, result in (("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1", 1),
                            ("r5k1/8/8/8/8/8/5PPP/6K1 b - - 0 1", -1)):
            game = SelfPlayGame(config, np.random.default_rng(0))
            game.tree = SearchTree(chess.Board(fen))
            config.temperature_plies = 0
            while game.run_to_leaf():
                count = len(game.tree.leaf.moves)
                game.tree.apply_evaluation(np.full(count, 1 / count, dtype=np.float32), 0.0)
            self.assertEqual(game.outcome, (result, 'checkmate'))
            self.assertEqual(game.training_arrays()['outcome'][-1], 1)      # the mating side

    @staticmethod
    def play_game(config, evaluation, rng=0, can_resign=None):
        game = SelfPlayGame(config, np.random.default_rng(rng))
        if can_resign is not None:
            game.can_resign = can_resign
        while game.run_to_leaf():
            game.tree.apply_evaluation(*evaluation(game.tree.leaf))
        return game

    def test_playout_cap_mixes_full_and_fast_searches(self):
        config = Config(tempfile.mkdtemp()).selfplay
        config.full_simulations, config.fast_simulations = 60, 12
        config.max_game_length, config.resign_threshold = 200, None
        game = self.play_game(config, fake_evaluation)
        arrays = game.training_arrays()
        self.assertEqual(len(arrays['full']), len(game.positions))
        self.assertTrue(0.1 < arrays['full'].mean() < 0.45)
        self.assertTrue(np.isfinite(arrays['q'].astype(np.float32)).all())
        self.assertTrue((np.abs(arrays['q'].astype(np.float32)) <= 1).all())

    def test_fast_searches_have_no_noise_or_forced_playouts(self):
        config = Config(tempfile.mkdtemp()).selfplay
        config.full_search_share = 0.0
        game = SelfPlayGame(config, np.random.default_rng(0))
        self.assertFalse(game.full)
        self.assertFalse(game.tree._noise_pending)
        self.assertEqual(game.tree.forced_k, 0.0)
        config.full_search_share = 1.0
        game = SelfPlayGame(config, np.random.default_rng(0))
        self.assertTrue(game.full and game.tree._noise_pending)
        self.assertEqual(game.tree.forced_k, config.forced_playouts_k)

    def test_forced_playouts_are_pruned_from_the_policy_target(self):
        tree = SearchTree(noise_eps=0.25, rng=np.random.default_rng(1))
        tree.forced_k = 2.0
        while tree.next_leaf(600) is not None:
            tree.apply_evaluation(*fake_evaluation(tree.leaf))
        root, target = tree.root, tree.policy_target_visits()
        best = int(root.N.argmax())
        self.assertEqual(target[best], root.N[best])
        self.assertTrue((target <= root.N).all())
        self.assertLess(target.sum(), root.N.sum())
        self.assertFalse(((target == 1) & (root.N > 1)).any())
        tree.forced_k = 0.0
        self.assertTrue((tree.policy_target_visits() == root.N).all())

    def test_forced_playouts_give_visited_moves_their_minimum(self):
        plain = SearchTree(noise_eps=0.25, rng=np.random.default_rng(2))
        forced = SearchTree(noise_eps=0.25, rng=np.random.default_rng(2))
        forced.forced_k = 2.0
        for tree in (plain, forced):
            while tree.next_leaf(400) is not None:
                tree.apply_evaluation(*fake_evaluation(tree.leaf))
        # More root moves get a real look with forced playouts
        self.assertGreater((forced.root.N >= 5).sum(), (plain.root.N >= 5).sum())

    @staticmethod
    def white_is_winning(node):
        count = len(node.moves)
        return np.full(count, 1 / count, dtype=np.float32), 0.99 if node.board.turn else -0.99

    def test_the_losing_side_resigns_after_two_low_values(self):
        config = Config(tempfile.mkdtemp()).selfplay
        config.full_simulations = config.fast_simulations = 20
        game = self.play_game(config, self.white_is_winning, can_resign=True)
        self.assertEqual(game.outcome, (1, 'resignation'))
        self.assertEqual(len(game.positions), 4)    # black resigns on its second move
        self.assertIsNone(game.resign_check())
        self.assertEqual(game.training_arrays()['outcome'].tolist(), [1, -1, 1, -1])

    def test_a_game_played_out_records_whether_resigning_was_wrong(self):
        config = Config(tempfile.mkdtemp()).selfplay
        config.full_simulations = config.fast_simulations = 20
        config.max_game_length = 40
        game = self.play_game(config, self.white_is_winning, can_resign=False)
        self.assertEqual(game.would_resign, chess.BLACK)
        self.assertNotEqual(game.outcome[1], 'resignation')
        self.assertEqual(game.resign_check(), game.outcome[0] != 1)

    def test_policy_loss_ignores_fast_searches_and_value_target_blends(self):
        torch.manual_seed(0)
        net = ChessNet(1, 8).eval()
        rng = np.random.default_rng(0)
        tree = SearchTree()
        moves = len(tree.root.moves)
        indices = np.full((4, 128), 65535, dtype=np.uint16)
        indices[:, :moves] = tree.root.indices
        batch = {'history': np.stack([tree.root_history()] * 4),
                 'state': np.full(4, tree.root.state, dtype=np.int64),
                 'indices': indices,
                 'visits': np.zeros((4, 128), dtype=np.uint16),
                 'outcome': np.array([1, -1, 0, 1], dtype=np.int8),
                 'full': np.array([True, True, False, False]),
                 'q': np.array([0.5, np.nan, 0.2, -0.4], dtype=np.float16)}
        batch['visits'][:, :moves] = rng.integers(0, 50, (4, moves))
        full_only = {k: v[:2] for k, v in batch.items()}
        device = torch.device('cpu')
        with torch.no_grad():
            policy, value = compute_loss(net, batch, device)
            policy_full, _ = compute_loss(net, full_only, device)
            _, blended = compute_loss(net, batch, device, q_weight=0.5)
            _, predicted = net(br.decode_planes(torch.from_numpy(batch['history'].view(np.int64)),
                                                torch.from_numpy(batch['state'])))
        self.assertAlmostEqual(policy.item(), policy_full.item(), places=3)
        # Only the first row has a full search with a value: its target is (1 + 0.5) / 2
        target = torch.tensor([0.75, -1.0, 0.0, 1.0])
        self.assertAlmostEqual(blended.item(), ((predicted.squeeze(1) - target) ** 2).mean().item(),
                               places=2)
        self.assertNotAlmostEqual(blended.item(), value.item(), places=4)

    def test_unreadable_best_model_is_not_replaced(self):
        config = Config(tempfile.mkdtemp())
        config.model.blocks, config.model.filters = 1, 8
        models = ModelManager(config)
        models.create_initial_best_model()
        with open(config.resource.best_weight_path, 'wb') as f:
            f.write(b'broken')
        with self.assertRaises(Exception):
            models.load_best_model()
        models.create_initial_best_model()
        with open(config.resource.best_weight_path, 'rb') as f:
            self.assertEqual(f.read(), b'broken')

    def test_fusing_batch_norm_does_not_change_the_network(self):
        net = ChessNet(2, 16).eval()
        x = torch.rand(4, 119, 8, 8)
        with torch.no_grad():
            before = net(x)
            after = net.fuse_for_inference()(x)
        for a, b in zip(before, after):
            self.assertTrue(torch.allclose(a, b, atol=1e-4))


class Evaluation(unittest.TestCase):

    @unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
    def test_results_are_not_read_before_the_gpu_is_done(self):
        path = tempfile.mkdtemp() + '/net.pth'
        torch.save(ChessNet(2, 16).state_dict(), path)
        for i in range(torch.cuda.device_count()):
            evaluator = Evaluator(path, f'cuda:{i}')
            trees = [SearchTree() for _ in range(8)]
            for tree in trees:
                tree.next_leaf(10)
            busy = torch.rand(6000, 6000, device=f'cuda:{i}')
            evaluator.submit(trees)     # warm up
            torch.cuda.synchronize(i)
            for _ in range(20):
                busy = busy @ busy * 1e-4
            _, _, output, event = evaluator.submit(trees)
            event.synchronize()
            self.assertTrue(torch.cuda.current_stream(f'cuda:{i}').query(), f"cuda:{i} still busy")
            self.assertTrue(torch.allclose(output[:, 1:].sum(1), torch.ones(8), atol=1e-3))

    def test_openings_are_distinct_and_repeatable(self):
        keys = {build_opening_position(i)[0]._transposition_key() for i in range(300)}
        self.assertEqual(len(keys), 300)
        self.assertEqual(build_opening_position(250)[0].fen(), build_opening_position(250)[0].fen())

    def test_first_pair_selects_new_openings(self):
        config = Config(tempfile.mkdtemp())
        runs = [play_match('random', 'material', 4, config, 2, first_pair=p) for p in (0, 500)]
        self.assertEqual([g['game_id'] for g in runs[0]['game_list']], [0, 1, 2, 3])
        self.assertEqual([g['game_id'] for g in runs[1]['game_list']], [1000, 1001, 1002, 1003])

    def test_equal_players_are_rarely_promoted(self):
        rng = random.Random(0)
        promoted = 0
        for _ in range(2000):
            games = [{'score': rng.choice([0, 0.5, 1]) * 1.0, 'plies': 1} for _ in range(400)]
            result = summarize(games)
            promoted += result['score'] - 1.645 * result['error'] > 0.5
        self.assertLess(promoted / 2000, 0.07)

    def test_confirmation_stops_most_lucky_promotions(self):
        rng = random.Random(0)

        def match(win, loss):
            games = [{'score': rng.choices([1.0, 0.5, 0.0], [win, 1 - win - loss, loss])[0],
                      'plies': 1} for _ in range(400)]
            return summarize(games)

        for win, loss, low, high in ((0.33, 0.33, 0, 0.02), (0.40, 0.30, 0.6, 1)):
            passed = confirmed = 0
            for _ in range(2000):
                first = match(win, loss)
                if first['score'] - 1.645 * first['error'] > 0.5:
                    passed += 1
                    confirmed += confirm(first, match(win, loss), 1.96)[1]
            self.assertTrue(low <= confirmed / 2000 <= high, (win, loss, passed, confirmed))

    @unittest.skipUnless(os.path.exists(STOCKFISH_PATH), "Stockfish is not installed")
    def test_stockfish_plays_full_games(self):
        config = Config(tempfile.mkdtemp())
        result = play_match('stockfish-1320', 'random', 8, config, 2)
        self.assertEqual(len({g['game_id'] for g in result['game_list']}), 8)
        self.assertGreater(result['score'], 0.8)

    def test_material_player_takes_a_free_queen(self):
        board = chess.Board("4k3/8/8/3q4/4P3/8/8/4K3 w - - 0 1")
        self.assertEqual(_reference_move('material', board, random.Random(0)).uci(), "e4d5")


if __name__ == '__main__':
    unittest.main()
