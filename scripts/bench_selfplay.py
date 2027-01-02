"""
Find the fastest way to run self-play: how many processes per GPU and games per process (the
batch size is half the games of a process), with and without torch.compile.

Every run starts the real self-play processes with the live best model, but in a temporary data
directory, so none of the games reach the training data. The total number of games stays the same
in all runs. The number that decides is evaluations per second: the search settings are the same,
so more evaluations mean proportionally more training data.

Stop self-play, training, evaluation and the Lichess bot first, then:
    python scripts/bench_selfplay.py                    about 15-20 minutes
    python scripts/bench_selfplay.py --runs 7x256 7x256c --seconds 30
A run is <processes per GPU>x<games per process>, with a c at the end for torch.compile.
Results are also added to logs/bench_selfplay.jsonl.
"""
import argparse
import json
import multiprocessing as mp
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.agent.evaluator import Evaluator  # noqa: E402
from src.config import Config  # noqa: E402
from src.training.match import available_devices  # noqa: E402
from src.training.selfplay import selfplay_process  # noqa: E402

DEFAULT_RUNS = ['14x128', '7x256', '4x448', '14x128c', '7x256c', '4x448c']
MAX_POWER_LIMIT = 105       # watts; at 140 W the GPUs reached 93-95 C
GPU_FIELDS = ('utilization.gpu', 'power.draw', 'temperature.gpu', 'power.limit')


def worker(index, device, config, stats_queue, counts):
    """The real self-play process, with its evaluations counted in shared memory"""
    submit = Evaluator.submit

    def counted_submit(self, trees):
        pending = submit(self, trees)
        counts[index] += len(trees)
        return pending

    Evaluator.submit = counted_submit
    selfplay_process(index, device, config, stats_queue)


def gpu_readings():
    """One list of GPU_FIELDS per GPU, or None when nvidia-smi does not work"""
    try:
        out = subprocess.run(['nvidia-smi', f"--query-gpu={','.join(GPU_FIELDS)}",
                              '--format=csv,noheader,nounits'],
                             capture_output=True, text=True, timeout=10)
        if out.returncode:
            return None
        return [[float(v) for v in line.split(',')] for line in out.stdout.strip().splitlines()]
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None


def cpu_times():
    with open('/proc/stat') as f:
        values = [int(v) for v in f.readline().split()[1:9]]
    return sum(values), values[3] + values[4]       # all, idle + waiting for the disk


def free_memory_gb():
    with open('/proc/meminfo') as f:
        return next(int(line.split()[1]) for line in f if line.startswith('MemAvailable')) / 2**20


def parse_run(text):
    compiled = text.endswith('c')
    processes, games = map(int, text.rstrip('c').split('x'))
    return processes, games, compiled


def measure(name, devices, warmup, seconds):
    per_gpu, games, compiled = parse_run(name)
    total = per_gpu * len(devices)
    context = mp.get_context('spawn')
    with tempfile.TemporaryDirectory(prefix='aldarion-bench-') as directory:
        config = Config(directory)
        shutil.copy(Config().resource.best_weight_path, config.resource.best_weight_path)
        config.selfplay.games_per_process = games
        config.selfplay.compile_network = compiled
        queue = context.Queue()
        counts = context.Array('q', total, lock=False)      # one writer per slot
        processes = [context.Process(target=worker, daemon=True, args=(
            i, devices[i % len(devices)], config, queue, counts)) for i in range(total)]
        started = time.time()
        try:
            for process in processes:
                process.start()

            def check():
                dead = [p.exitcode for p in processes if not p.is_alive()]
                if dead:
                    raise RuntimeError(f"{name}: {len(dead)} processes died, exit codes {dead}")
                while not queue.empty():        # or the processes block on a full queue
                    queue.get()

            # Loading and compiling do not count: wait until every process is well under way
            while min(counts) < 20 * games:
                check()
                if time.time() - started > 300:
                    raise RuntimeError(f"{name}: not all processes got going within 5 minutes")
                time.sleep(0.5)
            ready = time.time() - started
            end = time.time() + warmup
            while time.time() < end:
                check()
                time.sleep(0.5)

            before, cpu_before, begin = list(counts), cpu_times(), time.time()
            readings = []
            while time.time() - begin < seconds:
                check()
                reading = gpu_readings()
                if reading:
                    readings.append(reading)
                time.sleep(1)
            after, cpu_after, elapsed = list(counts), cpu_times(), time.time() - begin
            memory = free_memory_gb()
        finally:
            for process in processes:
                if process.pid:
                    process.terminate()
            for process in processes:
                if process.pid:
                    process.join(20)
                    if process.is_alive():
                        process.kill()
                        process.join()

    per_process = [(b - a) / elapsed for a, b in zip(before, after)]
    busy = 1 - (cpu_after[1] - cpu_before[1]) / max(1, cpu_after[0] - cpu_before[0])
    return {
        'run': name, 'batch': games // 2, 'compiled': compiled, 'processes': total,
        'total_games': total * games, 'seconds': round(elapsed, 1), 'start_seconds': round(ready, 1),
        'evaluations_per_second': round(sum(per_process)),
        'per_gpu': [round(sum(per_process[g::len(devices)])) for g in range(len(devices))],
        'cpu_percent': round(busy * 100, 1), 'free_memory_gb': round(memory, 1),
        'gpus': [{field: round(statistics.mean(r[g][i] for r in readings), 1)
                  for i, field in enumerate(GPU_FIELDS)}
                 for g in range(len(readings[0]))] if readings else None,
    }


def describe(result):
    gpus = '  '.join(f"{g['utilization.gpu']:.0f}% {g['power.draw']:.0f}W {g['temperature.gpu']:.0f}C"
                     for g in result['gpus']) if result['gpus'] else 'no GPU readings'
    return (f"{result['run']:>8}  batch {result['batch']:>3}  "
            f"{result['evaluations_per_second']:>7,} evaluations/s  "
            f"(per GPU {', '.join(f'{v:,}' for v in result['per_gpu'])})  "
            f"CPU {result['cpu_percent']:.0f}%  GPU {gpus}  "
            f"free RAM {result['free_memory_gb']:.0f} GB  ready after {result['start_seconds']:.0f} s")


def preflight(force):
    """Reasons not to start: something else uses the GPUs, or they may get too hot"""
    problems = []
    running = subprocess.run(['pgrep', '-af', '--', r'-m src\.(run|uci)'], capture_output=True, text=True)
    workers = [line for line in running.stdout.splitlines()
               if 'tmux' not in line and 'pgrep' not in line]
    if workers:
        problems.append("still running:\n    " + '\n    '.join(workers))
    readings = gpu_readings()
    if readings is None:
        problems.append("nvidia-smi does not work, so the power limit and the temperature are unknown")
    elif any(r[3] > MAX_POWER_LIMIT for r in readings):
        problems.append("the GPUs are not limited to 100 W. Run:\n"
                        "    sudo nvidia-smi -pm 1 && sudo nvidia-smi -pl 100")
    for problem in problems:
        print(f"{'Ignored' if force else 'Problem'}: {problem}", flush=True)
    if problems and not force:
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--runs', nargs='+', default=DEFAULT_RUNS)
    parser.add_argument('--warmup', type=float, default=30)
    parser.add_argument('--seconds', type=float, default=60, help="measured time per run")
    parser.add_argument('--devices', nargs='+', default=None, help="default: all GPUs")
    parser.add_argument('--no-repeat', action='store_true',
                        help="do not repeat the first and the fastest run at the end")
    parser.add_argument('--force', action='store_true', help="run in spite of the checks")
    args = parser.parse_args()
    for run in args.runs:
        parse_run(run)
    preflight(args.force)
    devices = args.devices or available_devices()
    log_path = os.path.join(Config().resource.log_dir, 'bench_selfplay.jsonl')

    results = []

    def run(name):
        try:
            result = measure(name, devices, args.warmup, args.seconds)
        except RuntimeError as error:
            print(f"{name:>8}  FAILED: {error}", flush=True)
            return
        results.append(result)
        print(describe(result), flush=True)
        with open(log_path, 'a') as f:
            f.write(json.dumps({'time': time.strftime('%F %T'), 'forced': args.force, **result}) + '\n')

    for name in args.runs:
        run(name)
    if not results:
        sys.exit(1)
    if not args.no_repeat:
        # The differences only count if they are larger than those between two equal runs
        fastest = max(results, key=lambda r: r['evaluations_per_second'])['run']
        print("Repeating the first and the fastest run", flush=True)
        for name in dict.fromkeys([args.runs[0], fastest]):
            run(name)

    speeds = {}
    for result in results:
        speeds.setdefault(result['run'], []).append(result['evaluations_per_second'])
    base = statistics.mean(speeds.get(args.runs[0], [results[0]['evaluations_per_second']]))
    print(f"\nAverage speed compared with {args.runs[0]}:")
    for name, values in sorted(speeds.items(), key=lambda item: -statistics.mean(item[1])):
        print(f"{name:>8}  {statistics.mean(values):>7,.0f} evaluations/s  "
              f"{statistics.mean(values) / base - 1:+.1%}  (runs: {', '.join(f'{v:,}' for v in values)})")


if __name__ == '__main__':
    main()
