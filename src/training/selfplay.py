"""One self-play process: many games at once, with their leaves evaluated in batches."""
import os
import time

import numpy as np
import torch

from src.agent.evaluator import Evaluator
from src.agent.mcts import SearchTree, describe_result
from src.lib.data_manager import MAX_POLICY, NO_MOVE, DataManager


class SelfPlayGame:
    """A game in progress together with the positions recorded so far"""

    def __init__(self, config, rng):
        self.config = config
        self.tree = SearchTree(c_puct=config.c_puct, fpu_reduction=config.fpu_reduction,
                               dirichlet_alpha=config.dirichlet_alpha,
                               noise_eps=config.noise_eps, rng=rng)
        self.positions = []
        self.outcome = None
        self.target = config.simulation_num_per_move

    def run_to_leaf(self):
        """Search and play until the network is needed (True) or the game is over (False)"""
        while self.tree.next_leaf(self.target) is None:
            self._play_move()
            if self.outcome is not None:
                return False
        return True

    def _play_move(self):
        tree, config = self.tree, self.config
        root = tree.root
        indices = np.full(MAX_POLICY, NO_MOVE, dtype=np.uint16)
        visits = np.zeros(MAX_POLICY, dtype=np.uint16)
        order = np.argsort(-root.N, kind='stable')[:MAX_POLICY]
        indices[:len(order)] = np.asarray(root.indices)[order]
        visits[:len(order)] = root.N[order]
        self.positions.append((tree.root_history(), root.state, indices, visits, root.board.turn))

        early = len(self.positions) <= config.temperature_plies
        move = root.moves[tree.choose_move(config.temperature if early else 0.0)]
        tree.advance(move)
        self.target = tree.simulation_target(config.simulation_num_per_move)
        self.outcome = describe_result(tree.root, len(self.positions), config.max_game_length)

    def training_arrays(self):
        history, state, indices, visits, turns = zip(*self.positions)
        result = self.outcome[0]
        return {
            'history': np.stack(history),
            'state': np.array(state, dtype=np.int64),
            'indices': np.stack(indices),
            'visits': np.stack(visits),
            'outcome': np.array([result if t else -result for t in turns], dtype=np.int8),
        }


def selfplay_process(process_id, device, config, stats_queue):
    """Play forever with the latest best model. Ends when the parent process is gone."""
    os.nice(5)      # training and evaluation go first
    torch.set_num_threads(1)
    parent = os.getppid()
    sp = config.selfplay
    rng = np.random.default_rng()
    data_manager = DataManager(config)
    weight_path = config.resource.best_weight_path

    version = os.stat(weight_path).st_mtime_ns
    evaluator = Evaluator(weight_path, device)
    half = max(1, sp.games_per_process // 2)
    # While the GPU evaluates one group, the CPU searches in the other
    groups = [[SelfPlayGame(sp, rng) for _ in range(half)] for _ in range(2)]
    pending = [None, None]
    finished, stored, evaluations = [], 0, 0
    last_check = last_report = time.time()

    while True:
        for g, games in enumerate(groups):
            if pending[g] is not None:
                evaluator.collect(pending[g])
            for i, game in enumerate(games):
                while not game.run_to_leaf():
                    finished.append(game.training_arrays())
                    stored += len(game.positions)
                    stats_queue.put(('game', game.outcome, len(game.positions)))
                    game = games[i] = SelfPlayGame(sp, rng)
            pending[g] = evaluator.submit([game.tree for game in games])
            evaluations += len(games)

        if stored >= sp.positions_per_file:
            data_manager.write({k: np.concatenate([f[k] for f in finished]) for k in finished[0]},
                               process_id)
            finished, stored = [], 0

        now = time.time()
        if now - last_report > 10:
            stats_queue.put(('evaluations', evaluations))
            evaluations, last_report = 0, now
        if now - last_check > 5:
            last_check = now
            if os.getppid() != parent:
                return
            latest = os.stat(weight_path).st_mtime_ns
            if latest != version:
                evaluator.load(weight_path)
                version = latest
