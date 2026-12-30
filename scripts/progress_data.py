"""
Collects the training history from the logs into one JSON file, for charts and write-ups.

    python scripts/progress_data.py            # writes docs/progress.json and docs/data/*.json

docs/data/ holds the same data as separate tables ({rows, meta}, with this script's own code in
meta), for the charts on the progress page.

- Elo of every champion, fitted to all progress-check games at once (against Stockfish,
  the material player, generation 1 and the champion 5 generations back). Promotion
  matches are left out: a candidate is only promoted after a lucky-or-good result, so they
  overstate each gain. The Elo scale is pinned to Stockfish limited to 2000, so the
  other Stockfish levels are fitted too, which shows how well our conditions match their
  labels.
- Loss of every saved candidate (training games and the newest, not yet trained on, games).
- When each change to training happened, as a training step.
"""
import json
import math
import os
import re
import sys
from datetime import datetime

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

ANCHOR, ANCHOR_ELO = 'stockfish-2000', 2000.0

# Changes that affected the trained network, at the step where they took effect. Changes
# that only affect play on Lichess (batched search and so on) are in LICHESS_CHANGES.
CHANGES = [
    {'step': 41750, 'label': 'Window 1.5M → 24M positions', 'pr': 20, 'kind': 'change'},
    {'step': 122000, 'label': 'Learning rate 0.02 → 0.002', 'pr': 22, 'kind': 'change'},
    {'step': 200000, 'end': 244000, 'label': '400 simulations per move (reverted)', 'pr': 27, 'kind': 'trial'},
    {'step': 252000, 'label': 'Network 10×128 → 15×192', 'pr': 30, 'kind': 'change'},
    {'step': 354000, 'end': 364000, 'label': 'Learning rate 0.02 again (reverted)', 'pr': 31, 'kind': 'trial'},
    {'step': 374000, 'end': 416000, 'label': '3 samples per position (reverted)', 'pr': 33, 'kind': 'trial'},
    {'step': 416000, 'label': 'Promotions need a confirmation match', 'pr': 34, 'kind': 'change'},
]
LICHESS_CHANGES = [
    {'time': '2026-12-24T11:12', 'label': 'Batched GPU search (+392 Elo at equal time)', 'pr': 24},
]


def read_matches(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def fit_elo(games, anchor, anchor_elo, iterations=4000):
    """
    Maximum-likelihood Elo of every player from (a, b, score, count) results, with draws
    counted as half a win, by gradient ascent. Returns ratings and standard errors.
    """
    players = sorted({p for a, b, _, _ in games for p in (a, b)})
    index = {p: i for i, p in enumerate(players)}
    a = np.array([index[g[0]] for g in games])
    b = np.array([index[g[1]] for g in games])
    score = np.array([g[2] for g in games], dtype=float)
    count = np.array([g[3] for g in games], dtype=float)
    k = math.log(10) / 400
    r = np.zeros(len(players))
    fixed = index[anchor]
    for _ in range(iterations):
        p = 1 / (1 + np.exp(-k * (r[a] - r[b])))
        grad = np.zeros_like(r)
        np.add.at(grad, a, count * (score - p))
        np.add.at(grad, b, -count * (score - p))
        info = np.zeros_like(r)
        np.add.at(info, a, count * p * (1 - p))
        np.add.at(info, b, count * p * (1 - p))
        step = grad / (k * np.maximum(info, 1e-9))
        step[fixed] = 0
        r += np.clip(step, -200, 200) * 0.5
        r -= r[fixed]
    # Standard errors from the information matrix, with the anchor held fixed
    p = 1 / (1 + np.exp(-k * (r[a] - r[b])))
    w = count * p * (1 - p) * k * k
    n = len(players)
    hessian = np.zeros((n, n))
    np.add.at(hessian, (a, a), w)
    np.add.at(hessian, (b, b), w)
    np.add.at(hessian, (a, b), -w)
    np.add.at(hessian, (b, a), -w)
    keep = [i for i in range(n) if i != fixed]
    cov = np.linalg.pinv(hessian[np.ix_(keep, keep)])
    errors = np.zeros(n)
    errors[keep] = np.sqrt(np.maximum(np.diag(cov), 0))
    return {p: (r[i] + anchor_elo, errors[i]) for p, i in index.items()}


def champion_steps(evaluation_log):
    """Generation -> (training step of the promoted candidate, promotion time)"""
    pattern = re.compile(r'^(\S+ \S+) - INFO - PROMOTED step_(\d+)\.pth to generation (\d+)')
    out = {0: (0, None)}
    with open(evaluation_log) as f:
        for line in f:
            m = pattern.match(line)
            if m:
                out[int(m.group(3))] = (int(m.group(2)), m.group(1))
    return out


def losses(training_log):
    pattern = re.compile(r'^(\S+ \S+) - INFO - Step (\d+): policy loss ([\d.]+), value loss ([\d.]+) '
                         r'\(unseen games: ([\d.na]+), ([\d.na]+)\)(?:, guessing ([\d.na]+))?')
    out = []
    with open(training_log) as f:
        for line in f:
            m = pattern.match(line)
            if m:
                def num(s):
                    return None if s in (None, 'nan') else float(s)
                out.append({'time': m.group(1), 'step': int(m.group(2)),
                            'policy': num(m.group(3)), 'value': num(m.group(4)),
                            'unseen_policy': num(m.group(5)), 'unseen_value': num(m.group(6)),
                            'guess_value': num(m.group(7))})
    return out


def network_size(step):
    return '10×128' if step < 252000 else '15×192'


def main():
    logs = os.path.join(ROOT, 'logs')
    matches = read_matches(os.path.join(logs, 'matches.jsonl'))
    steps = champion_steps(os.path.join(logs, 'evaluation.log'))

    games, progress = [], []
    for m in matches:
        if not m.get('progress'):
            continue
        a, b = m['player_a'].replace('.pth', ''), m['player_b'].replace('.pth', '')
        for g in m['game_list']:
            games.append((a, b, g['score'], 1))
        progress.append({'time': m['time'], 'a': a, 'b': b, 'score': m['score'],
                         'error': m['error'], 'elo': m['elo'], 'games': m['games']})
    ratings = fit_elo(games, ANCHOR, ANCHOR_ELO)

    generations = []
    for name, (elo, error) in sorted(ratings.items()):
        if not name.startswith('gen_'):
            continue
        gen = int(name[4:])
        step, promoted = steps.get(gen, (None, None))
        generations.append({'gen': gen, 'step': step, 'promoted': promoted, 'elo': round(elo, 1),
                            'error': round(error, 1), 'network': network_size(step or 0)})
    references = {name: {'elo': round(elo, 1), 'error': round(error, 1)}
                  for name, (elo, error) in ratings.items() if not name.startswith('gen_')}

    out = {
        'generated': datetime.now().isoformat(timespec='seconds'),
        'elo_note': (f"Maximum-likelihood fit of all {len(games):,} progress-check games, pinned to "
                     f"{ANCHOR} = {ANCHOR_ELO:.0f}. Aldarion searched 100 simulations per move, "
                     f"Stockfish 10,000 nodes."),
        'generations': generations,
        'references': references,
        'progress_matches': progress,
        'losses': losses(os.path.join(logs, 'training.log')),
        'changes': CHANGES,
        'lichess_changes': LICHESS_CHANGES,
    }
    loss_rows = out['losses']
    for i, row in enumerate(loss_rows):     # unseen losses come from a few thousand positions each
        for field in ('unseen_policy', 'unseen_value'):
            window = [r[field] for r in loss_rows[max(0, i - 4):i + 1] if r[field] is not None]
            row[field + '_avg5'] = round(sum(window) / len(window), 4) if window else None

    os.makedirs(os.path.join(ROOT, 'docs', 'data'), exist_ok=True)
    path = os.path.join(ROOT, 'docs', 'progress.json')
    with open(path, 'w') as f:
        json.dump(out, f, indent=1)

    with open(os.path.abspath(__file__)) as f:
        code = f.read()
    meta = [{'label': 'progress_data.py', 'value': code, 'type': 'code', 'lang': 'python'},
            {'label': 'Input', 'value': 'logs/matches.jsonl, logs/evaluation.log, logs/training.log'},
            {'label': 'Made', 'value': out['generated']}]
    tables = {
        'generations': generations,
        'losses': loss_rows,
        'changes': [dict(c, end=c.get('end')) for c in CHANGES],
        'stockfish': [{'player': name, **r} for name, r in sorted(references.items(),
                                                                  key=lambda kv: kv[1]['elo'])],
    }
    for name, rows in tables.items():
        extra = [{'label': 'Elo scale', 'value': out['elo_note']}] if name in ('generations', 'stockfish') else []
        with open(os.path.join(ROOT, 'docs', 'data', name + '.json'), 'w') as f:
            json.dump({'rows': rows, 'meta': meta + extra}, f)
    print(f"{len(generations)} generations, {len(out['losses'])} loss points, "
          f"{len(games):,} games. Wrote {path}")
    for name, r in sorted(references.items(), key=lambda kv: kv[1]['elo']):
        print(f"  {name:16s} {r['elo']:7.0f} ± {r['error']:.0f}")


if __name__ == '__main__':
    main()
