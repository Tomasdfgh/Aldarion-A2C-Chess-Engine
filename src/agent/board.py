"""
Board encoding for Aldarion.

Positions are packed into 64 bit integers while they travel through the search and
the training data, and are only unpacked into input planes on the GPU.

Input planes (119, 8, 8)
------------------------
8 time steps x 14 planes, oldest first and the current position last:
    0-5    pieces of the player to move NOW  (pawn, rook, knight, bishop, queen, king)
    6-11   pieces of the opponent
    12     how many times the position has occurred in the game so far, min(n, 3) / 3
    13     halfmove clock / 100
then 7 planes describing the current position:
    0-3    castling rights: own kingside, own queenside, opponent's kingside, queenside
    4      en passant target square
    5      1 if white is to move
    6      fullmove number / 100

All 8 time steps are shown from the perspective of the player who is to move in the
CURRENT position (not of whoever was to move back then), so a piece stays in the same
plane and on the same square through the whole history. The board is flipped vertically
when black is to move, so a player always moves up the board.

Policy (8, 8, 73)
-----------------
(row, col) is the square the piece moves from, the plane is the kind of move:
    0-55   queen-like moves: direction (N, NE, E, SE, S, SW, W, NW) * 7 + distance - 1
           (queen promotions are ordinary one-square moves)
    56-63  knight moves
    64-72  underpromotions: direction (forward, left, right) * 3 + piece (n, b, r)
"""
import chess
import numpy as np
import torch

HISTORY_STEPS = 8
RECORD_SIZE = 13        # 12 piece bitboards + 1 packed (repetitions, halfmove clock)
POLICY_SIZE = 8 * 8 * 73

_KNIGHT_MOVES = [(2, 1), (1, 2), (-1, 2), (-2, 1), (-2, -1), (-1, -2), (1, -2), (2, -1)]
_DIRECTIONS = [(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)]
_UNDERPROMOTIONS = [chess.KNIGHT, chess.BISHOP, chess.ROOK]


# ----------------------------------------------------------------------------
# Moves
# ----------------------------------------------------------------------------

def _policy_index(from_square, to_square, promotion):
    """Policy index of a move by the player moving up the board, or -1 if impossible."""
    row, col = 7 - from_square // 8, from_square % 8
    d_row = 7 - to_square // 8 - row
    d_col = to_square % 8 - col

    if promotion in _UNDERPROMOTIONS:
        plane = 64 + (0, 1, 2)[d_col] * 3 + _UNDERPROMOTIONS.index(promotion)
    elif (d_row, d_col) in _KNIGHT_MOVES:
        plane = 56 + _KNIGHT_MOVES.index((d_row, d_col))
    elif (d_row or d_col) and (d_row == 0 or d_col == 0 or abs(d_row) == abs(d_col)):
        direction = (int(np.sign(d_row)), int(np.sign(d_col)))
        plane = _DIRECTIONS.index(direction) * 7 + max(abs(d_row), abs(d_col)) - 1
    else:
        return -1
    return (row * 8 + col) * 73 + plane


_MOVE_TABLE = [_policy_index(f, t, None) for f in range(64) for t in range(64)]
_PROMOTION_TABLE = {
    (f, t, p): _policy_index(f, t, p)
    for f in range(48, 56) for t in range(56, 64) if abs(t % 8 - f % 8) <= 1
    for p in _UNDERPROMOTIONS
}


def move_to_index(move, turn):
    """Policy index of a chess.Move made by `turn`."""
    flip = 0 if turn else 56
    if move.promotion and move.promotion != chess.QUEEN:
        return _PROMOTION_TABLE[move.from_square ^ flip, move.to_square ^ flip, move.promotion]
    return _MOVE_TABLE[(move.from_square ^ flip) * 64 + (move.to_square ^ flip)]


def moves_to_indices(moves, turn):
    """Policy indices of a list of moves."""
    flip = 0 if turn else 56
    return [
        _MOVE_TABLE[(m.from_square ^ flip) * 64 + (m.to_square ^ flip)]
        if m.promotion is None or m.promotion == chess.QUEEN else move_to_index(m, turn)
        for m in moves
    ]


# ----------------------------------------------------------------------------
# Packed positions
# ----------------------------------------------------------------------------

def pack_position(board, repetitions):
    """Pack the pieces, repetition count and halfmove clock of one time step."""
    w, b = board.occupied_co[chess.WHITE], board.occupied_co[chess.BLACK]
    p, r, n, bi, q, k = (board.pawns, board.rooks, board.knights,
                         board.bishops, board.queens, board.kings)
    return np.array((p & w, r & w, n & w, bi & w, q & w, k & w,
                     p & b, r & b, n & b, bi & b, q & b, k & b,
                     min(repetitions, 3) | min(board.halfmove_clock, 100) << 8), dtype=np.uint64)


def pack_state(board):
    """Pack side to move, castling rights, en passant square and move number."""
    rights = board.castling_rights
    state = int(board.turn)
    if rights:
        state |= (bool(rights & chess.BB_H1) << 1 | bool(rights & chess.BB_A1) << 2 |
                  bool(rights & chess.BB_H8) << 3 | bool(rights & chess.BB_A8) << 4)
    if board.ep_square is not None and board.has_legal_en_passant():
        state |= (board.ep_square + 1) << 8
    return state | board.fullmove_number << 16


def decode_planes(history, state):
    """
    Turn packed positions into network input.

    history: int64 tensor (batch, 8, 13), state: int64 tensor (batch,)
    Returns a float32 tensor (batch, 119, 8, 8).
    """
    batch = history.shape[0]
    bits = torch.arange(64, device=history.device)
    white = (state & 1).bool()

    pieces = ((history[:, :, :12, None] >> bits) & 1).view(batch, 8, 12, 8, 8)
    # Squares are numbered from rank 1, which is the top row for black already.
    white_view = pieces.flip(3)
    black_view = torch.cat([pieces[:, :, 6:], pieces[:, :, :6]], dim=2)
    pieces = torch.where(white.view(-1, 1, 1, 1, 1), white_view, black_view).float()

    packed = history[:, :, 12]
    counters = torch.stack([(packed & 0xff) / 3.0, (packed >> 8) / 100.0], dim=2)
    counters = counters[..., None, None].expand(-1, -1, -1, 8, 8)
    steps = torch.cat([pieces, counters], dim=2).view(batch, 8 * 14, 8, 8)

    castling = torch.stack([(state >> i) & 1 for i in (1, 2, 3, 4)], dim=1)
    castling = torch.where(white[:, None], castling, castling.roll(2, dims=1))

    ep_square = ((state >> 8) & 0xff) - 1
    ep_square = torch.where(white, ep_square ^ 56, ep_square)
    has_ep = ((state >> 8) & 0xff) > 0
    ep = ((ep_square[:, None] == bits) & has_ep[:, None]).view(batch, 1, 8, 8).float()

    def fill(values):
        return values.float()[..., None, None].expand(-1, -1, 8, 8)

    return torch.cat([
        steps, fill(castling), ep, fill(white[:, None]), fill((state >> 16)[:, None] / 100.0)
    ], dim=1)
