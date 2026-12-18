import random

import chess


STANDARD_OPENING_LINES = [
    ("Ruy Lopez", ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6"]),
    ("Italian Game", ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f8c5"]),
    ("Scotch Game", ["e2e4", "e7e5", "g1f3", "b8c6", "d2d4", "e5d4"]),
    ("Four Knights", ["e2e4", "e7e5", "g1f3", "b8c6", "b1c3", "g8f6"]),
    ("Sicilian Najdorf", ["e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4", "f3d4", "g8f6", "b1c3", "a7a6"]),
    ("Sicilian Dragon", ["e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4", "f3d4", "g8f6", "b1c3", "g7g6"]),
    ("French Advance", ["e2e4", "e7e6", "d2d4", "d7d5", "e4e5", "c7c5"]),
    ("French Exchange", ["e2e4", "e7e6", "d2d4", "d7d5", "e4d5", "e6d5"]),
    ("Caro-Kann Advance", ["e2e4", "c7c6", "d2d4", "d7d5", "e4e5", "c8f5"]),
    ("Caro-Kann Classical", ["e2e4", "c7c6", "d2d4", "d7d5", "b1c3", "d5e4", "c3e4"]),
    ("Queen's Gambit Declined", ["d2d4", "d7d5", "c2c4", "e7e6", "b1c3", "g8f6"]),
    ("Queen's Gambit Accepted", ["d2d4", "d7d5", "c2c4", "d5c4", "e2e3", "g8f6", "f1c4"]),
    ("Slav Defense", ["d2d4", "d7d5", "c2c4", "c7c6", "g1f3", "g8f6"]),
    ("King's Indian", ["d2d4", "g8f6", "c2c4", "g7g6", "b1c3", "f8g7", "e2e4", "d7d6"]),
    ("Nimzo-Indian", ["d2d4", "g8f6", "c2c4", "e7e6", "b1c3", "f8b4"]),
    ("Grunfeld", ["d2d4", "g8f6", "c2c4", "g7g6", "b1c3", "d7d5"]),
    ("Catalan", ["d2d4", "g8f6", "c2c4", "e7e6", "g2g3", "d7d5", "f1g2"]),
    ("English Symmetrical", ["c2c4", "c7c5", "g1f3", "g8f6", "b1c3", "b8c6"]),
    ("English Reversed Sicilian", ["c2c4", "e7e5", "b1c3", "g8f6", "g2g3", "d7d5"]),
    ("Reti", ["g1f3", "d7d5", "c2c4", "e7e6", "g2g3", "g8f6", "f1g2"]),
    ("King's Indian Attack", ["g1f3", "d7d5", "g2g3", "g8f6", "f1g2", "e7e6", "e1g1"]),
    ("Dutch Defense", ["d2d4", "f7f5", "g2g3", "g8f6", "f1g2", "e7e6"]),
    ("Benoni", ["d2d4", "g8f6", "c2c4", "c7c5", "d4d5", "e7e6"]),
    ("London System", ["d2d4", "d7d5", "c1f4", "g8f6", "e2e3", "e7e6", "g1f3"]),
]


def build_opening_position(pair_id):
    """
    Deterministic, distinct starting position number `pair_id` for a pair of games.

    Both games of a pair start here with colors swapped, so an unbalanced opening does
    not favor either player. The first 24 pairs are the plain opening lines. Later pairs
    cut a line short at a random point and add two random moves, because engines that
    play deterministically would otherwise just repeat the same games.

    Returns (board, name). The board keeps its move stack, which is the game history.
    """
    while len(_POSITIONS) <= pair_id:
        _add_position()
    board, name = _POSITIONS[pair_id]
    return board.copy(), name


_POSITIONS = []
_SEEN = set()
_RNG = random.Random(20240501)


def _add_position():
    number = len(_POSITIONS)
    while True:
        if number < len(STANDARD_OPENING_LINES):
            name, moves = STANDARD_OPENING_LINES[number]
            extra = 0
        else:
            name, moves = _RNG.choice(STANDARD_OPENING_LINES)
            moves = moves[:_RNG.randint(0, len(moves))]
            name, extra = f"{name} (varied)", 2

        board = chess.Board()
        for uci in moves:
            move = chess.Move.from_uci(uci)
            if move not in board.legal_moves:
                raise ValueError(f"Illegal move {uci} in opening line {name}")
            board.push(move)
        for _ in range(extra):
            board.push(_RNG.choice(list(board.legal_moves)))

        key = board._transposition_key()
        if key not in _SEEN and not board.is_game_over():
            _SEEN.add(key)
            _POSITIONS.append((board, name))
            return
