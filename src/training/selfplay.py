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
        self.rng = rng
        self.tree = SearchTree(c_puct=config.c_puct, fpu_reduction=config.fpu_reduction,
                               dirichlet_alpha=config.dirichlet_alpha,
                               noise_eps=config.noise_eps, rng=rng)
        self.positions = []
        self.outcome = None
        self.can_resign = (config.resign_threshold is not None
                           and rng.random() >= config.resign_playthrough)
        self.would_resign = None    # in a game played out: the side that would have resigned
        self.low = {True: False, False: False}  # last value of each side below the threshold
        self._choose_search()

    def _choose_search(self):
        """Full or fast search for the move at the root, see SelfPlayConfig.playout_cap"""
        config, tree = self.config, self.tree
        if config.playout_cap:
            self.full = bool(self.rng.random() < config.full_search_share)
            simulations = config.full_simulations if self.full else config.fast_simulations
        else:
            self.full, simulations = True, config.simulation_num_per_move
        tree.forced_k = config.forced_playouts_k if self.full and config.playout_cap else 0.0
        if not self.full:
            tree.skip_noise()
        self.target = tree.simulation_target(simulations)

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
        counts = tree.policy_target_visits() if self.full else root.N
        indices = np.full(MAX_POLICY, NO_MOVE, dtype=np.uint16)
        visits = np.zeros(MAX_POLICY, dtype=np.uint16)
        order = np.argsort(-counts, kind='stable')[:MAX_POLICY]
        indices[:len(order)] = np.asarray(root.indices)[order]
        visits[:len(order)] = counts[order]
        value = tree.best_value()
        self.positions.append((tree.root_history(), root.state, indices, visits, root.board.turn,
                               self.full, value))

        if self._resigns(root.board.turn, value):
            return
        early = len(self.positions) <= config.temperature_plies
        move = root.moves[tree.choose_move(config.temperature if early else 0.0)]
        tree.advance(move)
        self._choose_search()
        self.outcome = describe_result(tree.root, len(self.positions), config.max_game_length)

    def _resigns(self, turn, value):
        """Whether the side to move resigns (and the game ends) after this search"""
        threshold = self.config.resign_threshold
        if threshold is None:
            return False
        low = value < threshold
        resign, self.low[turn] = low and self.low[turn], low
        if not resign:
            return False
        if not self.can_resign:
            if self.would_resign is None:
                self.would_resign = turn
            return False
        self.outcome = (-1 if turn else 1), 'resignation'
        return True

    def training_arrays(self):
        history, state, indices, visits, turns, full, value = zip(*self.positions)
        result = self.outcome[0]
        return {
            'history': np.stack(history),
            'state': np.array(state, dtype=np.int64),
            'indices': np.stack(indices),
            'visits': np.stack(visits),
            'outcome': np.array([result if t else -result for t in turns], dtype=np.int8),
            'full': np.array(full, dtype=bool),
            'q': np.array(value, dtype=np.float16),
        }

    def resign_check(self):
        """For a game played out that would have been resigned: whether the resignation was
        wrong, that is the side that would have resigned did not lose. None otherwise."""
        if self.would_resign is None:
            return None
        lost = -1 if self.would_resign else 1
        return self.outcome[0] != lost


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
    evaluator = Evaluator(weight_path, device, compiled=sp.compile_network)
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
                    stats_queue.put(('game', game.outcome, len(game.positions),
                                     game.resign_check()))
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
