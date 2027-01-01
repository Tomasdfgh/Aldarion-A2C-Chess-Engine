"""
Monte Carlo tree search guided by the network (AlphaZero style).

A simulation walks down the tree with PUCT, evaluates one new position with the network
and backs the value up the path it took. There are no random rollouts.

Sign convention: a node's value is from the perspective of the player to move in that
node. The statistics of an edge (N, W, Q) are stored in the parent and are from the
parent's perspective, so a child's value is negated on the way up and a node simply
picks the edge with the highest Q + U. A checkmated node is worth -1.

The search never calls the network itself. `next_leaf` returns a position that needs an
evaluation and `apply_evaluation` hands the result back, which lets the caller evaluate
leaves from many games in a single GPU batch. A single game can still fill a batch with
`next_leaves`, which uses a virtual loss (see there).
"""
from collections import Counter

import chess
import numpy as np

from .board import HISTORY_STEPS, RECORD_SIZE, moves_to_indices, pack_position, pack_state

MATE = -1.0
DRAW = 0.0


class Node:
    __slots__ = ('board', 'key', 'record', 'state', 'terminal', 'value', 'moves', 'indices',
                 'P', 'N', 'W', 'Q', 'children', 'visits', 'expanded')

    def __init__(self, board, repetitions):
        self.board = board
        self.key = board._transposition_key()
        self.record = pack_position(board, repetitions)
        self.visits = 0
        self.expanded = False
        self.terminal = None
        self.value = 0.0

        self.moves = list(board.legal_moves)
        if not self.moves:
            self.terminal = MATE if board.is_check() else DRAW
        elif (repetitions >= 3 or board.halfmove_clock >= 100
              or chess.popcount(board.occupied) <= 4 and board.is_insufficient_material()):
            self.terminal = DRAW

        if self.terminal is None:
            self.state = pack_state(board)
            self.indices = moves_to_indices(self.moves, board.turn)

    def expand(self, priors, value, fpu_reduction):
        count = len(self.moves)
        self.value = value
        self.P = priors
        self.N = np.zeros(count, dtype=np.float32)
        self.W = np.zeros(count, dtype=np.float32)
        # Unvisited moves are assumed to be a little worse than the position itself.
        self.Q = np.full(count, max(-1.0, value - fpu_reduction), dtype=np.float32)
        self.children = [None] * count
        self.expanded = True


class PendingLeaf:
    """
    One leaf of a batch from `SearchTree.next_leaves`. The evaluator treats it like a tree
    with one pending leaf.
    """
    __slots__ = ('tree', 'path', 'leaf')

    def __init__(self, tree, path, leaf):
        self.tree, self.path, self.leaf = tree, path, leaf

    def write_leaf(self, out):
        self.tree._write_history(self.path, self.leaf, out)

    def apply_evaluation(self, priors, value):
        self.tree._finish_leaf(self.path, self.leaf, priors, value)


class SearchTree:
    """The game played so far plus the search tree below the current position."""

    def __init__(self, board=None, c_puct=1.5, fpu_reduction=0.2,
                 dirichlet_alpha=0.3, noise_eps=0.0, rng=None):
        """`board` may carry a move stack, which then becomes the game history."""
        board = chess.Board() if board is None else board
        self.c_puct = c_puct
        self.forced_k = 0.0         # forced playouts at the root, see `_walk`
        self.fpu_reduction = fpu_reduction
        self.dirichlet_alpha = dirichlet_alpha
        self.noise_eps = noise_eps
        self.rng = rng or np.random.default_rng()

        self.past_records = []      # packed positions before the root
        self.past_keys = Counter()  # occurrences of each position before the root
        self.path = None
        self.leaf = None

        replay = board.root()
        self.root = Node(replay.copy(stack=False), 1)
        for move in board.move_stack:
            self.advance(move)
        self._noise_pending = noise_eps > 0

    # -- search ----------------------------------------------------------------

    def simulation_target(self, simulations):
        """
        Root visits to search to for this move. Visits inherited from the previous move
        count, but at least half of the simulations are always new.
        """
        return max(simulations, self.root.visits + simulations // 2)

    def next_leaf(self, simulations):
        """
        Run simulations until one needs the network and return its leaf node, or
        return None once the root has been visited `simulations` times.
        """
        root = self.root
        if not root.expanded:
            self.path, self.leaf = [], root
            return root
        if self._noise_pending:
            self._add_root_noise()

        while root.visits < simulations:
            path, node = self._walk()
            if node.terminal is None:
                self.path, self.leaf = path, node
                return node
        return None

    def _walk(self):
        """
        One walk down the tree with PUCT. Returns (path, node): either a terminal node, whose
        value is already backed up, or a leaf that needs the network.
        """
        node, path = self.root, []
        while True:
            score = node.Q + (self.c_puct * max(node.visits, 1) ** 0.5) * node.P / (1.0 + node.N)
            if self.forced_k and node is self.root:
                # Forced playouts (KataGo): a root move that has been visited but has fewer
                # than sqrt(k * P * visits) visits goes first
                short = (node.N > 0) & (node.N < np.sqrt(self.forced_k * node.P * node.visits))
                if short.any():
                    score = np.where(short, score + 1e6, score)
            i = int(score.argmax())
            path.append((node, i))
            child = node.children[i]
            if child is None:
                child = node.children[i] = self._make_child(node, i, path)
            node = child
            if node.terminal is not None:
                self._backup(path, node.terminal)
                return path, node
            if not node.expanded:
                return path, node

    def next_leaves(self, simulations, batch_size):
        """
        Like `next_leaf`, but return up to `batch_size` leaves for one network call. Each walk
        down the tree is the same PUCT selection. Until its leaf is evaluated, its path counts
        as a visit that lost (a virtual loss), which steers the next walks to other leaves.
        `apply_evaluation` of each returned leaf removes the virtual loss again and backs up
        the real value, so afterwards the tree is the same as after those simulations one at
        a time, except that later walks of a batch could not use the results of earlier ones.
        Returns an empty list once the root has been visited `simulations` times.
        """
        root = self.root
        if not root.expanded:
            return [PendingLeaf(self, [], root)]
        if self._noise_pending:
            self._add_root_noise()

        leaves, waiting = [], set()
        # Visits in flight count towards `simulations`, so the target is never overshot
        while len(leaves) < batch_size and root.visits < simulations:
            path, node = self._walk()
            if node.terminal is not None:
                continue
            if id(node) in waiting:
                # The tree has not changed since this leaf was chosen, so every further walk
                # would end here too. Evaluate what we have.
                break
            waiting.add(id(node))
            self._add_virtual_loss(path)
            leaves.append(PendingLeaf(self, path, node))
        return leaves

    @staticmethod
    def _add_virtual_loss(path):
        for node, i in path:
            node.visits += 1
            node.N[i] += 1
            node.W[i] -= 1.0
            node.Q[i] = node.W[i] / node.N[i]

    def _finish_leaf(self, path, leaf, priors, value):
        for node, i in path:
            node.visits -= 1
            node.N[i] -= 1
            node.W[i] += 1.0
            # An edge without visits goes back to the first-play value that expand gave it
            node.Q[i] = (node.W[i] / node.N[i] if node.N[i]
                         else max(-1.0, node.value - self.fpu_reduction))
        leaf.expand(priors, value, self.fpu_reduction)
        self._backup(path, value)

    def apply_evaluation(self, priors, value):
        """Finish the simulation started by `next_leaf` with the network's output."""
        self.leaf.expand(priors, value, self.fpu_reduction)
        self._backup(self.path, value)
        self.path = self.leaf = None

    def _make_child(self, node, i, path):
        board = node.board.copy(stack=False)
        board.push(node.moves[i])
        board.clear_stack()
        repetitions = 1
        if board.halfmove_clock >= 4:
            key = board._transposition_key()
            repetitions += self.past_keys.get(key, 0)
            repetitions += sum(1 for ancestor, _ in path if ancestor.key == key)
        return Node(board, repetitions)

    @staticmethod
    def _backup(path, value):
        for node, i in reversed(path):
            value = -value
            node.visits += 1
            node.N[i] += 1
            node.W[i] += value
            node.Q[i] = node.W[i] / node.N[i]

    def skip_noise(self):
        """Search the current root without Dirichlet noise."""
        self._noise_pending = False

    def best_value(self):
        """Search value of the most visited root move, for the player to move at the root."""
        root = self.root
        return float(root.Q[int(root.N.argmax())])

    def policy_target_visits(self):
        """
        Root visit counts for the policy target. With forced playouts, a move other than the
        most visited loses the visits it would not have got without them: as many as were
        forced, as long as its PUCT score stays below that of the most visited move. A move
        left with one visit or none is dropped (KataGo's policy target pruning).
        """
        root = self.root
        visits = root.N.copy()
        if not self.forced_k:
            return visits
        best = int(visits.argmax())
        scale = self.c_puct * max(root.visits, 1) ** 0.5
        best_score = root.Q[best] + scale * root.P[best] / (1.0 + visits[best])
        forced = np.sqrt(self.forced_k * root.P * root.visits)
        for i in np.flatnonzero(visits):
            if i == best or root.Q[i] >= best_score:
                continue
            # The fewest visits at which its PUCT score is still at most the best one's
            fewest = np.ceil(scale * root.P[i] / (best_score - root.Q[i]) - 1.0)
            kept = min(visits[i], max(visits[i] - np.floor(forced[i]), fewest, 0.0))
            visits[i] = 0.0 if kept < visits[i] and kept <= 1 else kept
        return visits

    def _add_root_noise(self):
        root = self.root
        noise = self.rng.dirichlet([self.dirichlet_alpha] * len(root.moves))
        root.P = ((1 - self.noise_eps) * root.P + self.noise_eps * noise).astype(np.float32)
        self._noise_pending = False

    # -- playing ---------------------------------------------------------------

    def choose_move(self, temperature=0.0):
        """Index of the move to play, based on the root visit counts."""
        visits = self.root.N
        if temperature == 0:
            # Break ties by value so that the choice is deterministic and sensible
            best = np.flatnonzero(visits == visits.max())
            return int(best[self.root.Q[best].argmax()])
        weights = visits.astype(np.float64) ** (1.0 / temperature)
        return int(self.rng.choice(len(weights), p=weights / weights.sum()))

    def advance(self, move):
        """Play a move and keep the part of the tree below it."""
        root = self.root
        i = root.moves.index(move)
        child = root.children[i] if root.expanded else None
        if child is None:
            child = self._make_child(root, i, [(root, i)])
        self.past_keys[root.key] += 1
        self.past_records.append(root.record)
        self.root = child
        self._noise_pending = self.noise_eps > 0

    # -- network input ---------------------------------------------------------

    def write_leaf(self, out):
        """
        Write the last 8 positions ending in the pending leaf into `out`, a zeroed
        uint64 array of shape (8, 13). Oldest first.
        """
        self._write_history(self.path, self.leaf, out)

    def _write_history(self, path, leaf, out):
        records = [node.record for node, _ in path[-(HISTORY_STEPS - 1):]]
        records.append(leaf.record)
        missing = HISTORY_STEPS - len(records)
        if missing > 0:
            records = self.past_records[-missing:] + records
        out[HISTORY_STEPS - len(records):] = records

    def root_history(self):
        out = np.zeros((HISTORY_STEPS, RECORD_SIZE), dtype=np.uint64)
        records = (self.past_records[-(HISTORY_STEPS - 1):] + [self.root.record])
        out[HISTORY_STEPS - len(records):] = records
        return out


def describe_result(node, plies, max_plies):
    """
    Outcome of a finished game as (result, reason), where result is +1 for a white win,
    -1 for a black win and 0 for a draw. Returns None while the game is still going.
    """
    board = node.board
    if node.terminal == MATE:
        return (-1, 'checkmate') if board.turn else (1, 'checkmate')
    if node.terminal is not None:
        if not node.moves:
            return 0, 'stalemate'
        if board.is_insufficient_material():
            return 0, 'insufficient material'
        if board.halfmove_clock >= 100:
            return 0, '50-move rule'
        return 0, 'threefold repetition'
    if plies >= max_plies:
        return 0, 'move limit'
    return None
