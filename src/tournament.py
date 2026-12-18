"""
Tournament between past champions and the fixed reference opponents.

This is the check for real progress: ratings should rise with the generation, and scores
against the reference opponents should too.
"""
import math
import os

from src.lib.model_manager import ModelManager
from src.training.match import REFERENCES, play_match
from src.worker.evaluation_worker import format_result, log_match


def pick_evenly(items, count):
    """Up to `count` items including the first and the last"""
    if len(items) <= count:
        return items
    return [items[round(i * (len(items) - 1) / (count - 1))] for i in range(count)]


def fit_elo(players, results, iterations=2000):
    """
    Maximum likelihood Elo ratings, with the first player at 0. One virtual draw per
    pairing keeps ratings finite for players that win or lose every game.
    """
    ratings = {p: 0.0 for p in players}
    for _ in range(iterations):
        for player in players:
            actual = expected = weight = 0.0
            for (a, b), (score, games) in results.items():
                if player not in (a, b):
                    continue
                opponent = b if player == a else a
                points = score * games if player == a else (1 - score) * games
                p = 1 / (1 + 10 ** ((ratings[opponent] - ratings[player]) / 400))
                actual += points + 0.5
                expected += p * (games + 1)
                weight += p * (1 - p) * (games + 1)
            step = (actual - expected) / max(weight, 1e-9) * 400 / math.log(10)
            ratings[player] += max(-100.0, min(100.0, step))
    base = ratings[players[0]]
    return {p: r - base for p, r in ratings.items()}


def run_tournament(config, max_champions=6, games=100):
    champions = pick_evenly(ModelManager(config).get_champions(), max(2, max_champions))
    if not champions:
        print("There are no champions yet. Run: python -m src.run init")
        return
    players = ['random', 'material'] + champions
    assert set(players[:2]) == set(REFERENCES)

    results = {}
    for i, a in enumerate(players):
        for b in players[:i]:
            if b in REFERENCES and a in REFERENCES:
                continue
            result = play_match(a, b, games, config)
            results[a, b] = (result['score'], result['games'])
            log_match(config, a, b, result, tournament=True)
            print(f"{os.path.basename(a):>14} vs {os.path.basename(b):<14} {format_result(result)}",
                  flush=True)

    ratings = fit_elo(players, results)
    print("\nElo relative to the random player:")
    for player in sorted(players, key=ratings.get, reverse=True):
        print(f"{os.path.basename(player):>14}  {ratings[player]:6.0f}")
