#!/usr/bin/env python3
"""
Simple live view of the training run. It only reads the logs, so Ctrl+C is always safe.

    scripts/watch.py            refresh every 5 seconds
    scripts/watch.py --once     print once and exit
"""
import argparse
import glob
import os
import re
import shutil
import subprocess
import time
from datetime import datetime

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TIME = r'^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) - '
RESULT = r'\+(\d+) =(\d+) -(\d+), ([\d.]+)% ± ([\d.]+)%'


def read_log(log_dir, name):
    try:
        with open(os.path.join(log_dir, name + '.log'), errors='replace') as f:
            return f.read()
    except FileNotFoundError:
        return ''


def running_workers():
    """Which of self, opt and eval are running, from /proc"""
    found = set()
    for path in glob.glob('/proc/[0-9]*/cmdline'):
        try:
            with open(path, 'rb') as f:
                args = f.read().decode(errors='replace').split('\0')
        except OSError:
            continue
        if 'src.run' in args[:-1]:
            found.add(args[args.index('src.run') + 1])
    return found


def gpu_line():
    try:
        out = subprocess.run(
            ['nvidia-smi', '--query-gpu=temperature.gpu,power.draw', '--format=csv,noheader,nounits'],
            capture_output=True, text=True, timeout=5, check=True).stdout
        gpus = [line.split(', ') for line in out.strip().splitlines()]
        return '   '.join(f"GPU{i} {t}°C{' HOT' if int(t) > 90 else ''} {float(p):.0f}W"
                          for i, (t, p) in enumerate(gpus))
    except (OSError, ValueError, subprocess.SubprocessError):
        return 'GPU info not available'


def short(name):
    """gen_0003.pth -> gen 3, step_00000500.pth -> step 500"""
    match = re.match(r'(gen|step)_(\d+)', name)
    return f"{match[1]} {int(match[2])}" if match else name


def clock(stamp):
    return datetime.strptime(stamp, '%Y-%m-%d %H:%M:%S').strftime('%b %d %H:%M')


def saved_positions():
    """Positions in the data files, whose names end in their number of positions"""
    files = glob.glob(os.path.join(PROJECT, 'data', 'training_data', 'play_*_n*.npz'))
    return sum(int(re.search(r'_n(\d+)\.npz$', f)[1]) for f in files)


def selfplay_lines(log):
    reports = re.findall(TIME + r'INFO - (\d+) games \(white (\d+), black (\d+), draws (\d+)\), '
                         r'(\d+) plies.*?([\d,]+) positions/h', log, re.M)
    if not reports:
        return ['no games finished yet']
    total = sum(int(r[1]) for r in reports)
    positions = sum(int(r[1]) * int(r[5]) for r in reports)
    _, games, _, _, draws, plies, speed = reports[-1]
    return [f"{total:,} games   about {positions:,} positions played",
            f"{saved_positions():,} positions saved for training",
            f"speed: {speed} positions/h",
            f"latest: {int(draws) / int(games):.0%} draws, {plies} plies per game"]


def training_lines(log, count):
    steps = re.findall(TIME + r'INFO - Step (\d+): .*?unseen games: ([\d.nan]+), ([\d.nan]+)\)'
                       r'(?:, guessing ([\d.nan]+))?',
                       log, re.M)
    if not steps:
        if saved_positions() < 50000:
            return ['waiting for 50,000 saved positions']
        return ['enough data, first results appear soon']
    lines = [f"{'':12}  {'step':>7}  {'policy':>6}  {'value':>6}  {'guess':>6}"]
    shown = steps[-count:]
    if steps[0] not in shown:
        shown = [steps[0]] + shown      # the first one, for comparison
    for stamp, step, policy, value, guess in shown:
        lines.append(f"{clock(stamp)}  {int(step):>7,}  {float(policy):6.3f}  {float(value):6.3f}  {guess[:5]:>6}")
    return lines


def evaluation_lines(log, count):
    """One block per candidate: its verdict, then each test"""
    candidates = []
    for line in log.splitlines():
        match = re.match(TIME + r'INFO - (step_\d+\.pth) vs (?:best \((.+?)\)|older champion (\S+)): '
                         + RESULT, line)
        if match:
            stamp, name, best, older, *_, score, error = match.groups()
            score = f"{float(score):.0f}% ±{float(error):.0f}"
            if best:
                candidates.append({'name': name, 'verdict': 'test 2 running',
                                   'tests': [f"test 1, champion ({short(best)}): {score}"]})
            elif candidates:
                candidates[-1]['tests'].append(f"test 2, older ({short(older)}): {score}")
            if candidates:
                candidates[-1]['time'] = stamp
            continue
        match = re.search(r'INFO - (?:PROMOTED \S+ to generation (\d+)|Rejected )', line)
        if match and candidates:
            candidates[-1]['verdict'] = f"PROMOTED to gen {match[1]}" if match[1] else 'REJECTED'

    lines = []
    for c in candidates[-count:]:
        lines.append(f"{clock(c['time'])}  {short(c['name'])}: {c['verdict']}")
        for i, test in enumerate(c['tests']):
            failed = c['verdict'] == 'REJECTED' and i == len(c['tests']) - 1
            lines.append(f"    {test}  {'failed' if failed else 'passed'}")
    return lines or ['no results yet']


def promotion_lines(log, count):
    lines = []
    for line in log.splitlines():
        match = re.match(TIME + r'INFO - PROMOTED (\S+) to generation (\d+)', line)
        if match:
            lines.append(f"{clock(match[1])}  gen {match[3]} ({short(match[2])})")
            continue
        match = re.match(TIME + r'INFO - PROGRESS (\S+) vs (\S+): ' + RESULT, line)
        if match and lines:
            lines[-1] += f"\n    vs {short(match[3].rstrip(':'))}: {float(match[7]):.0f}% ±{float(match[8]):.0f}"
    total = len(lines)
    return [f"{total} so far"] + '\n'.join(lines[-count:]).splitlines() if lines else ['none yet']


def render(log_dir, count):
    logs = {name: read_log(log_dir, name) for name in ('selfplay', 'training', 'evaluation')}
    running = running_workers()
    out = [f"ALDARION   {datetime.now():%b %d %H:%M:%S}", gpu_line()]
    stopped = [label for key, label in (('self', 'self-play'), ('opt', 'training'),
                                        ('eval', 'evaluation')) if key not in running]
    out.append('NOT RUNNING: ' + ', '.join(stopped) if stopped else 'all 3 workers running')
    for name, log in logs.items():
        errors = re.findall(TIME + r'ERROR - (.*)', log, re.M)
        if errors:
            out.append(f"{len(errors)} errors in {name}.log, last {clock(errors[-1][0])}: "
                       f"{errors[-1][1][:60]}")

    few = (count + 1) // 2      # these take several lines each
    sections = (
        ('SELF-PLAY', selfplay_lines(logs['selfplay'])),
        ('TRAINING   unseen games: value should be below guess', training_lines(logs['training'], count)),
        ('EVALUATION   must pass both tests', evaluation_lines(logs['evaluation'], few)),
        ('PROMOTIONS   with progress checks', promotion_lines(logs['evaluation'], few)),
    )
    for title, lines in sections:
        out += ['', title] + ['  ' + line for line in lines]
    return '\n'.join(out)


def main():
    parser = argparse.ArgumentParser(description="Live view of the training run")
    parser.add_argument('--once', action='store_true', help="print once and exit")
    parser.add_argument('--rows', type=int, default=5, help="entries per section")
    parser.add_argument('--log-dir', default=os.path.join(PROJECT, 'logs'))
    args = parser.parse_args()
    count = max(1, args.rows)
    if args.once:
        print(render(args.log_dir, count))
        return
    # Draw on the terminal's separate full-screen page, like less or top do, so that
    # nothing piles up in the scrollback. Closing returns to the normal page.
    print('\033[?1049h\033[?25l', end='')
    try:
        while True:
            width, height = shutil.get_terminal_size()
            lines = render(args.log_dir, count).splitlines()
            lines = [line[:width - 1] for line in lines[:height - 2]]
            lines.append('Ctrl+C to close (training keeps running)'[:width - 1])
            print('\033[H\033[2J' + '\n'.join(lines), end='', flush=True)
            time.sleep(5)
    except KeyboardInterrupt:
        pass
    finally:
        print('\033[?25h\033[?1049l', end='', flush=True)


if __name__ == '__main__':
    main()
