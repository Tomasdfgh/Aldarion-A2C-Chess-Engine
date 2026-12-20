"""
Matches between two players, spread over several processes.

A player is the path of a weight file or the name of a fixed reference opponent:
    random    plays random legal moves
    material  looks 2 plies ahead plus captures, and only counts material
    stockfish-1320   Stockfish limited to about this Elo, from 1320 to 3190
The reference opponents never change, so scores against them show absolute progress.
"""
import math
import multiprocessing as mp
import os
import random
from concurrent.futures import ProcessPoolExecutor

import chess
import chess.engine
import torch

from src.agent.evaluator import Evaluator
from src.agent.mcts import SearchTree, describe_result
from src.agent.openings import build_opening_position

_VALUES = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}


def available_devices():
    count = torch.cuda.device_count()
    return [f'cuda:{i}' for i in range(count)] or ['cpu']


# ----------------------------------------------------------------------------
# Reference opponents
# ----------------------------------------------------------------------------

def _material(board):
    return sum(value * (chess.popcount(board.pieces_mask(piece, board.turn))
                        - chess.popcount(board.pieces_mask(piece, not board.turn)))
               for piece, value in _VALUES.items())


def _negamax(board, depth, alpha, beta):
    captures_only = depth <= 0
    if captures_only:
        score = _material(board)
        if score >= beta or depth <= -4:
            return score
        alpha = max(alpha, score)
        moves = board.generate_legal_captures()
    else:
        moves = list(board.legal_moves)
        if not moves:
            return -1000 - depth if board.is_check() else 0
        moves.sort(key=board.is_capture, reverse=True)
        score = -math.inf
    for move in moves:
        board.push(move)
        value = -_negamax(board, depth - 1, -beta, -alpha)
        board.pop()
        score = max(score, value)
        alpha = max(alpha, score)
        if alpha >= beta:
            break
    return score


def _reference_move(name, board, rng):
    moves = list(board.legal_moves)
    if name == 'random':
        return rng.choice(moves)
    rng.shuffle(moves)      # so that equally good moves are chosen at random
    board = board.copy(stack=False)
    best, best_score = None, -math.inf
    for move in moves:
        board.push(move)
        score = -_negamax(board, 1, -math.inf, -best_score)
        board.pop()
        if score > best_score:
            best, best_score = move, score
    return best


REFERENCES = ('random', 'material')

STOCKFISH_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))), 'engines', 'stockfish')
# A fixed number of nodes instead of a time, so its strength does not depend on how busy the
# CPU is. Stockfish's Elo scale was made for slower games, so the rating is approximate.
STOCKFISH_NODES = 10000


def is_stockfish(player):
    return player.startswith('stockfish-')


def is_network(player):
    return player not in REFERENCES and not is_stockfish(player)


def start_stockfish(player):
    if not os.path.exists(STOCKFISH_PATH):
        raise FileNotFoundError("Stockfish is missing. Run: scripts/get_stockfish.sh")
    engine = chess.engine.SimpleEngine.popen_uci(STOCKFISH_PATH, timeout=60)
    engine.configure({'Threads': 1, 'Hash': 16, 'UCI_LimitStrength': True,
                      'UCI_Elo': int(player.split('-')[1])})
    return engine


# ----------------------------------------------------------------------------
# Games
# ----------------------------------------------------------------------------

class MatchGame:
    """Game 2k and 2k + 1 share an opening; player 0 is white in the even one."""

    def __init__(self, game_id, players, settings, engines=None):
        self.game_id = game_id
        self.settings = settings
        self.white = game_id % 2            # which player has white
        board, self.opening = build_opening_position(game_id // 2)
        self.rng = random.Random(game_id)
        self.players = players
        self.engines = engines or {}
        self.board = board.copy()           # with all moves, so Stockfish sees repetitions
        self.plies = len(board.move_stack)
        # Each network searches its own tree
        self.trees = [SearchTree(board, c_puct=settings['c_puct'],
                                 fpu_reduction=settings['fpu_reduction']) for _ in players]
        self.target = settings['simulations']
        self.outcome = None

    def run_to_leaf(self):
        """Returns the player whose network is needed, or None when the game is over"""
        while self.outcome is None:
            board = self.trees[0].root.board
            mover = self.white if board.turn else 1 - self.white
            tree = self.trees[mover]
            player = self.players[mover]
            if is_stockfish(player):
                move = self.engines[player].play(
                    self.board, chess.engine.Limit(nodes=STOCKFISH_NODES)).move
            elif player in REFERENCES:
                move = _reference_move(player, board, self.rng)
            elif tree.next_leaf(self.target) is not None:
                return mover
            else:
                move = tree.root.moves[tree.choose_move()]
            for t in self.trees:
                t.advance(move)
            self.board.push(move)
            self.plies += 1
            self.target = self.trees[1 - mover].simulation_target(self.settings['simulations'])
            self.outcome = describe_result(self.trees[0].root, self.plies,
                                           self.settings['max_plies'])
        return None

    def summary(self):
        result, reason = self.outcome
        score = (result + 1) / 2
        return {
            'game_id': self.game_id,
            'opening': self.opening,
            'white': self.white,
            'score': score if self.white == 0 else 1 - score,    # for player 0
            'reason': reason,
            'plies': self.plies,
        }


def _play_games(players, game_ids, device, settings):
    """Play all the given games at once in this process"""
    torch.set_num_threads(1)
    evaluators = {p: Evaluator(p, device) for p in set(players) if is_network(p)}
    engines = {}
    try:
        for player in set(players):
            if is_stockfish(player):
                engines[player] = start_stockfish(player)
        games = [MatchGame(i, players, settings, engines) for i in game_ids]
        return _play_to_the_end(games, players, evaluators)
    finally:
        for engine in engines.values():
            engine.close()


def _play_to_the_end(games, players, evaluators):
    summaries = []
    while games:
        waiting = [[], []]
        active = []
        for game in games:
            mover = game.run_to_leaf()
            if mover is None:
                summaries.append(game.summary())
            else:
                waiting[mover].append(game.trees[mover])
                active.append(game)
        batches = [evaluators[players[i]].submit(w) for i, w in enumerate(waiting) if w]
        for batch in batches:
            Evaluator.collect(batch)
        games = active
    return summaries


def play_match(player_a, player_b, games, config, processes=None, first_pair=0):
    """
    Play `games` games (rounded up to full pairs) and return the result for player_a.
    If anything goes wrong in any process the whole match raises; broken games are never
    counted as draws.

    Networks play deterministically, so the same players and openings give the same games
    again. Use another `first_pair` to get new openings and therefore new games.
    """
    ev = config.eval
    settings = {'simulations': ev.simulation_num_per_move, 'c_puct': ev.c_puct,
                'fpu_reduction': ev.fpu_reduction, 'max_plies': ev.max_game_length}
    pairs = (games + 1) // 2
    processes = min(processes or ev.processes, pairs)
    devices = available_devices()
    with ProcessPoolExecutor(processes, mp_context=mp.get_context('spawn')) as pool:
        futures = []
        for p in range(processes):
            ids = [g for pair in range(first_pair + p, first_pair + pairs, processes)
                   for g in (2 * pair, 2 * pair + 1)]
            futures.append(pool.submit(_play_games, (player_a, player_b), ids,
                                       devices[p % len(devices)], settings))
        summaries = sorted((s for f in futures for s in f.result()), key=lambda s: s['game_id'])
    return summarize(summaries)


def summarize(summaries):
    """
    Score and its standard error. The error is computed from the pairs, because the two
    games of a pair share an opening and are not independent.
    """
    scores = [s['score'] for s in summaries]
    pairs = [(scores[i] + scores[i + 1]) / 2 for i in range(0, len(scores), 2)]
    mean = sum(pairs) / len(pairs)
    # The added pseudo pair of a win and a loss avoids an error of 0 in one-sided matches
    variance = (sum((p - mean) ** 2 for p in pairs) + 0.25) / max(1, len(pairs) - 1)
    error = math.sqrt(variance / len(pairs))
    return {
        'games': len(scores),
        'wins': scores.count(1.0),
        'draws': scores.count(0.5),
        'losses': scores.count(0.0),
        'score': mean,
        'error': error,
        'elo': elo_difference(mean, len(scores)),
        'plies': sum(s['plies'] for s in summaries) / len(summaries),
        'game_list': summaries,
    }


def elo_difference(score, games):
    """Elo difference implied by a score, clamped to what `games` games can show"""
    limit = 0.5 / games
    score = min(max(score, limit), 1 - limit)
    return 400 * math.log10(score / (1 - score))
