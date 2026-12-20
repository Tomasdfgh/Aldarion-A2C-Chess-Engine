"""
Watch the champion play against itself, game after game, until Ctrl+C:

    python -m src.view_game              # always the latest champion
    python -m src.view_game --gen 5      # an older one, to compare

Every new game starts with the newest champion. Nothing is saved.
"""
import argparse
import os
import shutil
import time

import chess
import numpy as np
import torch

from src.agent.evaluator import Evaluator
from src.agent.mcts import SearchTree, describe_result
from src.config import Config
from src.lib.model_manager import ModelManager

OPENING_PLIES = 16      # moves are picked with some randomness up to here, so games differ
MOVES_SHOWN = 10

CLEAR = "\033[H\033[2J\033[3J"
BOLD, DIM, RESET = "\033[1m", "\033[2m", "\033[0m"
LIGHT, DARK, MARKED = 180, 137, 143        # terminal color numbers
# The same symbols for both sides, told apart by color. The pawn is the outlined one because
# terminals may draw the filled pawn as an emoji, which ignores the color.
SYMBOLS = {chess.PAWN: "\u2659", chess.KNIGHT: "\u265e", chess.BISHOP: "\u265d",
           chess.ROOK: "\u265c", chess.QUEEN: "\u265b", chess.KING: "\u265a"}
WHITE_PIECE, BLACK_PIECE = "\033[1;38;5;231m", "\033[1;38;5;16m"


# A square is 4 characters wide and 2 lines high, which looks square in a terminal. The grid is
# shifted by half a character both ways so that the pieces sit exactly in the middle. Characters
# on the edge of a square therefore show several colors, using block symbols that fill some of
# their quarters: upper left 1, upper right 2, lower left 4, lower right 8.
QUARTERS = " \u2598\u259d\u2580\u2596\u258c\u259e\u259b\u2597\u259a\u2590\u259c\u2584\u2599\u259f\u2588"
BOARD_WIDTH = 36


def draw_board(board, last_move):
    marked = (last_move.from_square, last_move.to_square) if last_move else ()

    def color(x, y):
        """Color at half character x and half line y from the top left"""
        # The outermost squares reach a little further, so that the board has straight edges
        file, rank = min(max(x, 0), 63) // 8, 7 - min(max(y, 0), 31) // 4
        if chess.square(file, rank) in marked:
            return MARKED
        return LIGHT if (file + rank) % 2 else DARK

    lines = []
    for row in range(17):
        rank = 7 - row // 2
        line = f" {rank + 1} " if row % 2 else "   "
        for column in range(33):
            if row % 2 and column % 4 == 2:
                piece = board.piece_at(chess.square(column // 4, rank))
                if piece:
                    line += f"\033[48;5;{color(2 * column, 2 * row)}m"
                    line += (WHITE_PIECE if piece.color else BLACK_PIECE) + SYMBOLS[piece.piece_type]
                    line += RESET
                    continue
            x, y = 2 * column, 2 * row
            quarters = [color(x - 1, y - 1), color(x, y - 1), color(x - 1, y), color(x, y)]
            # A character has only two colors, so a marked square loses its tiny corners
            if len(set(quarters)) > 2:
                plain = LIGHT if quarters.count(LIGHT) < 2 else DARK
                quarters = [plain if c == MARKED else c for c in quarters]
            back = quarters[0]
            front = next((c for c in quarters if c != back), back)
            symbol = QUARTERS[sum(1 << i for i, c in enumerate(quarters) if c != back)]
            line += f"\033[38;5;{front}m\033[48;5;{back}m{symbol}{RESET}"
        lines.append(line)
    lines.append("     " + "   ".join("abcdefgh"))
    return lines


def move_rows(sans):
    """['e4', 'e5', 'Nf3'] -> ['1. e4 e5', '2. Nf3']"""
    return [f"{i // 2 + 1:>3}. {sans[i]:<8}{sans[i + 1] if i + 1 < len(sans) else ''}"
            for i in range(0, len(sans), 2)]


def show(name, game, board, last_move, white_value, sans, message=""):
    rows = move_rows(sans)
    lines = [f"{BOLD}{name} vs itself{RESET}   game {game}", ""]
    drawing = draw_board(board, last_move)
    # The moves go next to the board, or below it if the window is too narrow
    beside = shutil.get_terminal_size().columns >= BOARD_WIDTH + 26
    if beside:
        side = ["Moves"] + rows[-(len(drawing) - 2):]
        for i, row in enumerate(side):
            drawing[i] += "   " + row
    lines += drawing
    lines.append("")
    if white_value is not None:
        lines.append(f"It thinks: {white_value:+.2f}   {DIM}(+1 white wins, -1 black wins){RESET}")
    lines.append(f"{BOLD}{message}{RESET}" if message else
                 f"{'White' if board.turn else 'Black'} to move"
                 f"{', in check' if board.is_check() else ''}")
    if not beside:
        lines += ["", "Moves"] + rows[-MOVES_SHOWN:]
    print(CLEAR + "\n".join(lines), flush=True)


def play_game(evaluator, name, game, args):
    ev = Config().eval
    tree = SearchTree(c_puct=ev.c_puct, fpu_reduction=ev.fpu_reduction, rng=np.random.default_rng())
    sans, outcome = [], None
    show(name, game, tree.root.board, None, None, sans)

    while outcome is None:
        started = time.monotonic()
        target = tree.simulation_target(args.simulations)
        while tree.next_leaf(target) is not None:
            evaluator.collect(evaluator.submit([tree]))
        root = tree.root
        choice = tree.choose_move(args.temperature if len(sans) < OPENING_PLIES else 0.0)
        move = root.moves[choice]
        white_value = float(root.Q[choice]) * (1 if root.board.turn else -1)
        sans.append(root.board.san(move))
        time.sleep(max(0.0, args.delay - (time.monotonic() - started)))

        tree.advance(move)
        outcome = describe_result(tree.root, len(sans), ev.max_game_length)
        message = ""
        if outcome:
            winner = {1: "White wins", -1: "Black wins", 0: "Draw"}[outcome[0]]
            message = f"{winner} by {outcome[1]} after {(len(sans) + 1) // 2} moves"
        show(name, game, tree.root.board, move, white_value, sans, message)


def main(args):
    manager = ModelManager(Config())
    evaluator, loaded, game = None, None, 0
    device = args.device if torch.cuda.is_available() else 'cpu'
    while args.games is None or game < args.games:
        if args.gen is None:
            champions = manager.get_champions()
            path = champions[-1] if champions else None
        else:
            path = os.path.join(manager.resource.champion_dir, f"gen_{args.gen:04d}.pth")
        if path is None or not os.path.exists(path):
            raise SystemExit("That champion does not exist (yet).")
        if path != loaded:
            if evaluator is None:
                evaluator = Evaluator(path, device)
            else:
                evaluator.load(path)
            loaded = path
        name = f"gen {int(os.path.basename(path)[4:-4])}"
        game += 1
        play_game(evaluator, name, game, args)
        time.sleep(args.pause)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Watch the champion play against itself")
    parser.add_argument('--gen', type=int, help="watch this generation instead of the latest")
    parser.add_argument('--delay', type=float, default=1.5, help="seconds per move")
    parser.add_argument('--pause', type=float, default=8, help="seconds between games")
    parser.add_argument('--simulations', type=int, default=200)
    parser.add_argument('--temperature', type=float, default=0.5, help="randomness in the opening")
    parser.add_argument('--games', type=int, help="stop after this many games")
    parser.add_argument('--device', default='cuda:1')
    try:
        main(parser.parse_args())
    except KeyboardInterrupt:
        print()
