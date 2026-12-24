"""
Does a batched search with a virtual loss play better than one leaf at a time? Plays the
UCI engine against itself, the same network on both sides, with two search setups:

    # The real question: the same time per move, batched on a GPU against Lichess today
    python scripts/compare_search.py --a cuda:1/32 --b cpu/1 --movetime 1.0
    # What the virtual loss costs: the same number of positions per move
    python scripts/compare_search.py --a cuda:1/32 --b cpu/1 --nodes 400

A setup is device/batch size. Both games of a pair start from the same opening with the
colors swapped, and the openings differ from those of the evaluation matches.
"""
import argparse
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import chess
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.agent.openings import build_opening_position  # noqa: E402
from src.config import Config  # noqa: E402
from src.training.match import summarize  # noqa: E402
from src.uci import Engine  # noqa: E402

MAX_PLIES = 400
FIRST_PAIR = 7000


def make_engine(setup, weights):
    device, batch = setup.split('/')
    return Engine(weights, device, int(batch))


def play_game(engines, board, a_is_white, limits):
    """Score of player a, plies and nodes per move of each player"""
    nodes = [[], []]
    while board.outcome(claim_draw=True) is None and len(board.move_stack) < MAX_PLIES:
        player = 0 if (board.turn == chess.WHITE) == a_is_white else 1
        engine = engines[player]
        engine.set_position(board.copy())
        before = engine.tree.root.visits
        move = engine.search(**limits)
        nodes[player].append(engine.tree.root.visits - before)
        board.push(move)
    outcome = board.outcome(claim_draw=True)
    if outcome is None or outcome.winner is None:
        score = 0.5
    else:
        score = 1.0 if (outcome.winner == chess.WHITE) == a_is_white else 0.0
    return score, len(board.move_stack), nodes


def play_games(game_ids, setups, weights, limits):
    torch.set_num_threads(1)      # as on Lichess
    import src.uci
    src.uci.send = lambda message: None
    results = []
    for game_id in game_ids:
        board, _ = build_opening_position(FIRST_PAIR + game_id // 2)
        # A fresh engine for every game, so that no tree is carried over
        engines = [make_engine(s, weights) for s in setups]
        score, plies, nodes = play_game(engines, board, game_id % 2 == 0, limits)
        results.append({'game_id': game_id, 'score': score, 'plies': plies,
                        'nodes': [sum(n) / max(1, len(n)) for n in nodes]})
        print(f"game {game_id}: {score} for a, {plies} plies, nodes per move "
              f"a {results[-1]['nodes'][0]:.0f}, b {results[-1]['nodes'][1]:.0f}", flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--a', default='cuda:1/32', help="device/batch size of player a")
    parser.add_argument('--b', default='cpu/1', help="device/batch size of player b")
    parser.add_argument('--movetime', type=float, help="seconds per move")
    parser.add_argument('--nodes', type=int, help="positions searched per move")
    parser.add_argument('--games', type=int, default=100)
    parser.add_argument('--processes', type=int, default=4)
    parser.add_argument('--weights', default=Config().resource.best_weight_path)
    args = parser.parse_args()
    if (args.movetime is None) == (args.nodes is None):
        parser.error("give either --movetime or --nodes")
    limits = {'seconds': args.movetime} if args.movetime else {'nodes': args.nodes}

    games = args.games + args.games % 2
    ids = list(range(games))
    shares = [ids[2 * p::2 * args.processes] + ids[2 * p + 1::2 * args.processes]
              for p in range(args.processes)]
    started = time.monotonic()
    with ProcessPoolExecutor(args.processes, mp_context=mp.get_context('spawn')) as pool:
        futures = [pool.submit(play_games, sorted(share), (args.a, args.b), args.weights, limits)
                   for share in shares if share]
        results = sorted((r for f in futures for r in f.result()), key=lambda r: r['game_id'])

    result = summarize(results)
    nodes = [sum(r['nodes'][i] for r in results) / len(results) for i in (0, 1)]
    print(f"\n{args.a} vs {args.b}, {limits}: +{result['wins']} ={result['draws']} "
          f"-{result['losses']}, {result['score']:.1%} ± {result['error']:.1%}, "
          f"Elo {result['elo']:+.0f}. Nodes per move: a {nodes[0]:.0f}, b {nodes[1]:.0f}. "
          f"{(time.monotonic() - started) / 60:.0f} min", flush=True)


if __name__ == '__main__':
    main()
