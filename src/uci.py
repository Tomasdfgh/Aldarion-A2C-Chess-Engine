"""
UCI interface, so that Aldarion can play in chess programs and on Lichess:

    scripts/uci.sh                  # the latest champion
    scripts/uci.sh --gen 36         # always the same one
    scripts/uci.sh --device cuda:1 --batch 32   # many leaves per network call (virtual loss)

The search runs in its own thread, so "stop" and "quit" work at any time. Only UCI messages
are written to stdout, everything else goes to stderr.
"""
import argparse
import math
import os
import sys
import threading
import time
import traceback

import chess
import torch

from src.agent.board import moves_to_indices, pack_state
from src.agent.evaluator import Evaluator
from src.agent.mcts import SearchTree
from src.config import Config
from src.lib.model_manager import ModelManager

MIN_SIMULATIONS = 8         # even without any time left, or the first legal move is played
MAX_SIMULATIONS = 100000    # per move, about 4.7 KB of tree each, so up to about 460 MB
MOVES_TO_GO = 30            # the remaining time is spread over this many moves
MAX_CLOCK_SHARE = 0.2       # never use more of the remaining time than this for one move
INFO_INTERVAL = 1.0
MAX_PV = 12


def send(message):
    print(message, flush=True)


def time_budget(remaining, increment, moves_to_go=None, overhead=0.0):
    """Seconds to think about one move"""
    budget = remaining / (moves_to_go or MOVES_TO_GO) + 0.8 * increment
    return max(0.0, min(budget, remaining * MAX_CLOCK_SHARE) - overhead)


def centipawns(value):
    """Expected result in [-1, 1] to the centipawn scale that chess programs show"""
    return round(90 * math.tan(1.5637541897 * max(-0.999, min(0.999, value))))


class Engine:

    def __init__(self, weight_path, device='cpu', batch_size=1):
        config = Config().eval
        self.evaluator = Evaluator(weight_path, device)
        self.batch_size = batch_size
        self.search_settings = {'c_puct': config.c_puct, 'fpu_reduction': config.fpu_reduction}
        self.stop = threading.Event()
        self.new_game()

    def new_game(self):
        self.set_position(chess.Board())

    def set_position(self, board):
        """`board` carries the moves of the game. The tree is kept if the game just went on."""
        old = getattr(self, 'board', None)
        self.board = board
        if old is not None and old.root() == board.root():
            played = len(old.move_stack)
            if board.move_stack[:played] == old.move_stack:
                for move in board.move_stack[played:]:
                    self.tree.advance(move)
                return
        self.tree = SearchTree(board, **self.search_settings)

    def search(self, seconds=None, nodes=None, infinite=False):
        """Search until a limit is reached or `stop` is set. Returns the best move or None."""
        started = time.monotonic()
        root = self.tree.root
        if not root.moves:
            return None
        if root.terminal is not None:
            # The search scores a repetition or the 50-move rule as a draw, but the game
            # goes on until a player claims it, so a move is still needed.
            root.terminal = None
            root.state = pack_state(root.board)
            root.indices = moves_to_indices(root.moves, root.board.turn)

        new = MAX_SIMULATIONS if nodes is None else max(1, min(nodes, MAX_SIMULATIONS))
        if seconds is not None and len(root.moves) == 1:
            new = 1
        first = root.visits
        target = first + new
        enough = first + min(MIN_SIMULATIONS, new)
        reported = started
        while True:
            leaves = self.tree.next_leaves(target, self.batch_size)
            if not leaves:
                break
            self.evaluator.collect(self.evaluator.submit(leaves))
            now = time.monotonic()
            if root.visits >= enough and (
                    self.stop.is_set() or seconds is not None and now - started >= seconds):
                break
            if now - reported >= INFO_INTERVAL and root.visits:
                self._send_info(first, started)
                reported = now
        self._send_info(first, started)
        if infinite:
            self.stop.wait()        # UCI does not allow a move before "stop"
        return root.moves[self.tree.choose_move()]

    def _send_info(self, first, started):
        node, line = self.tree.root, []
        score = centipawns(float(node.Q[self.tree.choose_move()]))
        while node is not None and node.expanded and node.N.any() and len(line) < MAX_PV:
            i = int(node.N.argmax())
            line.append(node.moves[i].uci())
            node = node.children[i]
        elapsed = max(time.monotonic() - started, 1e-3)
        count = self.tree.root.visits - first
        send(f"info depth {len(line)} score cp {score} nodes {count} "
             f"nps {round(count / elapsed)} time {round(elapsed * 1000)} pv {' '.join(line)}")


def parse_position(words):
    """['startpos', 'moves', 'e2e4'] or ['fen', ..., 'moves', ...] -> board with its moves"""
    split = words.index('moves') if 'moves' in words else len(words)
    board = chess.Board() if words[0] == 'startpos' else chess.Board(' '.join(words[1:split]))
    for move in words[split + 1:]:
        board.push_uci(move)
    return board


def parse_go(words, turn, overhead):
    """Arguments for Engine.search"""
    values = {}
    for name, value in zip(words, words[1:]):
        if name in ('wtime', 'btime', 'winc', 'binc', 'movestogo', 'movetime', 'nodes'):
            values[name] = int(value)
    limits = {}
    if 'nodes' in values:
        limits['nodes'] = values['nodes']
    clock, increment = ('wtime', 'winc') if turn else ('btime', 'binc')
    if 'movetime' in values:
        limits['seconds'] = max(0.0, values['movetime'] / 1000 - overhead)
    elif clock in values:
        limits['seconds'] = time_budget(max(0, values[clock]) / 1000,
                                        values.get(increment, 0) / 1000,
                                        values.get('movestogo'), overhead)
    elif 'nodes' not in values:
        limits['infinite'] = True
    return limits


class Uci:

    def __init__(self, name, weight_path, device, batch_size=1):
        self.name, self.weight_path, self.device = name, weight_path, device
        self.batch_size = batch_size
        self.overhead = 0.1
        self.engine = None
        self.thread = None

    def run(self, lines):
        for line in lines:
            words = line.split()
            if not words:
                continue
            if words[0] == 'quit':
                break
            self.handle(words[0], words[1:])
        self.finish_search()

    def handle(self, command, words):
        if command == 'uci':
            send(f"id name Aldarion {self.name}")
            send("id author Thomas")
            send("option name Move Overhead type spin default 100 min 0 max 10000")
            send("option name Threads type spin default 1 min 1 max 64")
            send("uciok")
        elif command == 'isready':
            self.load()
            send("readyok")
        elif command == 'setoption':
            self.set_option(' '.join(words))
        elif command == 'stop':
            self.finish_search()
        elif command == 'ucinewgame':
            self.finish_search()
            self.load().new_game()
        elif command == 'position':
            self.finish_search()
            self.load().set_position(parse_position(words))
        elif command == 'go':
            self.finish_search()
            engine = self.load()
            engine.stop.clear()
            limits = parse_go(words, engine.board.turn, self.overhead)
            self.thread = threading.Thread(target=self.think, args=(limits,), daemon=True)
            self.thread.start()

    def set_option(self, text):
        name, _, value = text.partition(' value ')
        name = name.removeprefix('name ').strip().lower()
        if name == 'move overhead':
            self.overhead = int(value) / 1000
        elif name == 'threads':
            torch.set_num_threads(int(value))

    def load(self):
        if self.engine is None:
            self.engine = Engine(self.weight_path, self.device, self.batch_size)
            # The first network calls on a GPU are slow, so make them before the first move
            self.engine.search(nodes=8 * self.batch_size)
            self.engine.new_game()
        return self.engine

    def think(self, limits):
        try:
            move = self.engine.search(**limits)
            send(f"bestmove {move.uci() if move else '0000'}")
        except Exception:
            # Without a move the other program would wait forever, so end visibly instead
            traceback.print_exc()
            sys.stderr.flush()
            os._exit(1)

    def finish_search(self):
        if self.thread is not None:
            self.engine.stop.set()
            self.thread.join()
            self.thread = None


def main():
    parser = argparse.ArgumentParser(description="Aldarion as a UCI engine")
    parser.add_argument('--gen', type=int, help="play this generation instead of the latest")
    parser.add_argument('--device', default='cpu',
                        help="with --batch 1 the CPU is as fast as a GPU that is busy with training")
    parser.add_argument('--batch', type=int, default=1,
                        help="leaves per network call, with a virtual loss when above 1")
    args = parser.parse_args()

    champions = ModelManager(Config()).get_champions()
    generation = len(champions) - 1 if args.gen is None else args.gen
    if not 0 <= generation < len(champions):
        raise SystemExit("That champion does not exist (yet).")
    torch.set_num_threads(1)
    Uci(f"gen {generation}", champions[generation], args.device,
        max(1, args.batch)).run(sys.stdin)


if __name__ == "__main__":
    main()
