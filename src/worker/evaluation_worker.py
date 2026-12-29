"""
Evaluation worker: decides whether the latest candidate becomes the best model.
"""
import json
import logging
import os
import random
import time
from datetime import datetime

from src.lib.model_manager import ModelManager
from src.training.match import play_match, summarize

logger = logging.getLogger(__name__)

# Progress checks use openings that the promotion matches never use. With the same ones they
# would replay the very games that led to the promotion.
PROGRESS_FIRST_PAIR = 10000
# The confirmation match of a candidate that passed, on openings of its own for the same reason
CONFIRMATION_FIRST_PAIR = 20000


def log_match(config, player_a, player_b, result, **extra):
    """Append a match with all its games to logs/matches.jsonl"""
    entry = {'time': datetime.now().isoformat(timespec='seconds'),
             'player_a': os.path.basename(player_a), 'player_b': os.path.basename(player_b),
             **extra, **result}
    with open(config.resource.match_log_path, 'a') as f:
        f.write(json.dumps(entry) + '\n')


def format_result(result):
    return (f"+{result['wins']} ={result['draws']} -{result['losses']}, "
            f"{result['score']:.1%} ± {result['error']:.1%}, Elo {result['elo']:+.0f}")


def confirm(first, second, z):
    """Both matches together, and whether that is above 50% by `z` standard errors"""
    combined = summarize(first['game_list'] + second['game_list'])
    return combined, combined['score'] - z * combined['error'] > 0.5


def evaluate_candidate(config, models, candidate):
    """Returns True if the candidate should be promoted"""
    ev = config.eval
    name = os.path.basename(candidate)
    champions = models.get_champions()

    result = play_match(candidate, config.resource.best_weight_path, ev.game_num, config)
    better = result['score'] - ev.promotion_z * result['error'] > 0.5
    log_match(config, candidate, champions[-1], result, passed=better)
    logger.info(f"{name} vs best ({os.path.basename(champions[-1])}): {format_result(result)}")
    if not better:
        return False

    if ev.confirmation:
        second = play_match(candidate, config.resource.best_weight_path, ev.game_num, config,
                            first_pair=CONFIRMATION_FIRST_PAIR)
        combined, better = confirm(result, second, ev.confirmation_z)
        log_match(config, candidate, champions[-1], second, confirmation=True, passed=better)
        logger.info(f"{name} confirmation vs best: {format_result(second)}, "
                    f"together {format_result(combined)}")
        if not better:
            return False

    # Beating the latest champion is not enough if it means losing to an older one
    if ev.regression_check and len(champions) > 1:
        older = random.choice(champions[:-1][-10:])
        result = play_match(candidate, older, ev.regression_game_num, config)
        better = result['score'] > 0.5
        log_match(config, candidate, older, result, passed=better)
        logger.info(f"{name} vs older champion {os.path.basename(older)}: {format_result(result)}")
    return better


def check_progress(config, models):
    """
    Measure the new champion with fresh games that had no influence on its promotion:
    against the fixed reference opponent (Stockfish) and the champion 5 generations back. If
    promotions were only noise, the score against the older champion would stay around 50%.
    """
    champions = models.get_champions()
    newest = champions[-1]
    opponents = [config.eval.progress_opponent]
    if len(champions) > 6:
        opponents.append(champions[-6])
    for opponent in opponents:
        result = play_match(newest, opponent, config.eval.progress_game_num, config,
                            first_pair=PROGRESS_FIRST_PAIR)
        log_match(config, newest, opponent, result, progress=True)
        logger.info(f"PROGRESS {os.path.basename(newest)} vs {os.path.basename(opponent)}: "
                    f"{format_result(result)}")


def start_evaluation_worker(config):
    models = ModelManager(config)
    logger.info(f"Evaluating with {config.eval.game_num} games per candidate, "
                f"{config.eval.simulation_num_per_move} simulations per move")
    failures = 0
    try:
        while True:
            candidates = models.get_candidates()
            if not candidates or not models.has_best_model():
                time.sleep(10)
                continue

            # Newer candidates continue from older ones, so only the newest matters
            for stale in candidates[:-1]:
                models.archive(stale)
            candidate = candidates[-1]

            start = time.time()
            try:
                promoted = evaluate_candidate(config, models, candidate)
            except Exception:
                failures += 1
                logger.exception(f"Evaluation of {os.path.basename(candidate)} failed, "
                                 f"it will be repeated")
                if failures >= 5:
                    raise
                time.sleep(30)
                continue
            failures = 0

            name = os.path.basename(candidate)
            minutes = (time.time() - start) / 60
            if promoted:
                generation = models.promote(candidate)
                logger.info(f"PROMOTED {name} to generation {generation} ({minutes:.1f} min)")
                try:
                    check_progress(config, models)
                except Exception:
                    logger.exception("Progress check failed, continuing without it")
            else:
                models.archive(candidate)
                logger.info(f"Rejected {name} ({minutes:.1f} min)")
    except KeyboardInterrupt:
        logger.info("Evaluation worker stopped by user")
