"""
Watch the best model play against itself: python -m src.view_game [--simulations 400]
"""
import argparse
import os

import numpy as np
import torch

from src.agent.evaluator import Evaluator
from src.agent.mcts import SearchTree, describe_result
from src.config import Config


def display_board(board, last_move, value):
    os.system('cls' if os.name == 'nt' else 'clear')
    print("=" * 40)
    print(f"Move #{board.fullmove_number} - {'White' if board.turn else 'Black'} to move")
    print("=" * 40)
    print(board)
    if board.is_check():
        print("CHECK!")
    if last_move:
        print(f"\nLast move: {last_move} (the player expected a result of {value:+.2f})")


def play_exhibition_game(simulations, temperature):
    config = Config()
    weight_path = config.resource.best_weight_path
    if not os.path.exists(weight_path):
        print("No best model yet. Run: python -m src.run init")
        return

    evaluator = Evaluator(weight_path, 'cuda' if torch.cuda.is_available() else 'cpu')
    ev = config.eval
    tree = SearchTree(c_puct=ev.c_puct, fpu_reduction=ev.fpu_reduction, rng=np.random.default_rng())
    display_board(tree.root.board, None, 0)

    plies, outcome = 0, None
    while outcome is None:
        target = tree.simulation_target(simulations)
        while tree.next_leaf(target) is not None:
            evaluator.collect(evaluator.submit([tree]))
        root = tree.root
        # Some randomness in the opening, so that not every game is the same
        choice = tree.choose_move(temperature if plies < 16 else 0.0)
        move, value = root.moves[choice], root.Q[choice]
        tree.advance(move)
        plies += 1
        display_board(tree.root.board, move, value)
        outcome = describe_result(tree.root, plies, ev.max_game_length)

    result, reason = outcome
    print(f"\n{ {1: 'White wins', -1: 'Black wins', 0: 'Draw'}[result] } by {reason} after {plies} plies")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--simulations', type=int, default=400)
    parser.add_argument('--temperature', type=float, default=0.5)
    args = parser.parse_args()
    play_exhibition_game(args.simulations, args.temperature)
