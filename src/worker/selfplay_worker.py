"""
Self-play worker: keeps a set of self-play processes running and reports on them.
"""
import logging
import multiprocessing as mp
import queue
import time
from collections import Counter

from src.lib.data_manager import DataManager
from src.lib.model_manager import ModelManager
from src.training.match import available_devices
from src.training.selfplay import selfplay_process

logger = logging.getLogger(__name__)

REPORT_SECONDS = 120


def start_selfplay_worker(config):
    model_manager = ModelManager(config)
    data_manager = DataManager(config)
    sp = config.selfplay
    if not model_manager.has_best_model():
        model_manager.create_initial_best_model()

    devices = available_devices()
    context = mp.get_context('spawn')
    stats_queue = context.Queue()

    def launch(process_id):
        process = context.Process(target=selfplay_process, daemon=True, args=(
            process_id, devices[process_id % len(devices)], config, stats_queue))
        process.start()
        return process

    search = (f"{sp.full_simulations} simulations on {sp.full_search_share:.0%} of moves, "
              f"{sp.fast_simulations} on the rest" if sp.playout_cap
              else f"{sp.simulation_num_per_move} simulations per move")
    resign = ("no resigning" if sp.resign_threshold is None else
              f"resigning below {sp.resign_threshold} except in {sp.resign_playthrough:.0%} of games")
    logger.info(f"Starting {sp.processes} processes with {sp.games_per_process} games each on "
                f"{', '.join(devices)}, {search}, {resign}")
    processes = [launch(i) for i in range(sp.processes)]
    failures = 0
    total_games = 0
    results, reasons, positions, evaluations = Counter(), Counter(), 0, 0
    checked = wrong = 0     # games played out that would have been resigned, since the start
    last_report = time.time()

    try:
        while True:
            try:
                message = stats_queue.get(timeout=5)
                if message[0] == 'game':
                    _, (result, reason), plies, resign_wrong = message
                    if resign_wrong is not None:
                        checked += 1
                        wrong += resign_wrong
                    results[result] += 1
                    reasons[reason] += 1
                    positions += plies
                    failures = 0
                else:
                    evaluations += message[1]
            except queue.Empty:
                pass

            elapsed = time.time() - last_report
            if elapsed < REPORT_SECONDS:
                continue

            for i, process in enumerate(processes):
                if not process.is_alive():
                    failures += 1
                    logger.error(f"Process {i} died with exit code {process.exitcode}, restarting it")
                    processes[i] = launch(i)
            if failures > 3 * sp.processes:
                raise RuntimeError("Self-play processes keep dying without finishing a game")

            games = sum(results.values())
            total_games += games
            speed = f"{evaluations / elapsed:,.0f} evaluations/s"
            if games:
                logger.info(
                    f"{games} games (white {results[1]}, black {results[-1]}, draws {results[0]}), "
                    f"{positions / games:.0f} plies on average, "
                    f"{positions / elapsed * 3600:,.0f} positions/h, {speed}, "
                    f"{total_games:,} games in total. Endings: {dict(reasons.most_common())}")
                if checked:
                    logger.info(f"Resign check: {wrong} of {checked} games played out that would "
                                f"have been resigned were not lost ({wrong / checked:.1%})")
            else:
                logger.info(f"No games finished yet, {speed}")
            data_manager.archive_old_files()
            results, reasons, positions, evaluations = Counter(), Counter(), 0, 0
            last_report = time.time()
    except KeyboardInterrupt:
        logger.info("Self-play worker stopped by user")
    finally:
        for process in processes:
            process.terminate()
