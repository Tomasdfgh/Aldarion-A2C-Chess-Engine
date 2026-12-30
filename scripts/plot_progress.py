"""
Draws the training-progress charts from docs/progress.json (made by scripts/progress_data.py).

    pip install matplotlib
    python scripts/plot_progress.py         # writes docs/figures/*.png

Each chart comes wide (for the README) and portrait at 1080x1350 (for posting).
"""
import json
import os

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'docs', 'figures')

INK, MUTED, GRID, AXIS, REF = '#191919', '#666666', '#e7e7e7', '#c2c2c2', '#8a8a8a'
SERIES = ['#257de0', '#f47230']       # 10x128, 15x192 (and training, newest games)
SPAN = '#9a9a9a'
FONT = 'DejaVu Sans'

plt.rcParams.update({
    'font.family': FONT, 'font.size': 11, 'text.color': INK,
    'axes.edgecolor': AXIS, 'axes.labelcolor': MUTED, 'axes.linewidth': 1,
    'xtick.color': MUTED, 'ytick.color': MUTED, 'xtick.major.size': 0, 'ytick.major.size': 0,
    'axes.spines.top': False, 'axes.spines.right': False,
})


def steps_label(v, _=None):
    return f"{v / 1000:,.0f}K" if v >= 1000 else f"{v:,.0f}"


def style(ax, log=False):
    ax.grid(axis='y', color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.spines['left'].set_visible(False)
    ax.xaxis.set_major_formatter(FuncFormatter(steps_label))
    if log:
        ax.set_xscale('log')
        ax.set_xticks([1000, 3000, 10000, 30000, 100000, 300000])
        ax.xaxis.set_major_formatter(FuncFormatter(steps_label))
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlabel('training steps', loc='right', fontsize=10)


def draw_changes(ax, changes, numbers=True):
    """Dashed lines for kept changes, shaded spans for reverted trials, numbered on top"""
    lo, hi = ax.get_ylim()
    placed = []
    for i, c in enumerate(changes, 1):
        if c.get('end'):
            ax.axvspan(c['step'], c['end'], color=SPAN, alpha=0.18, linewidth=0, zorder=0)
        else:
            ax.axvline(c['step'], color=REF, linewidth=1.3, linestyle=(0, (6, 4)), zorder=1)
        if not numbers:
            continue
        x = ax.transData.transform((c['step'], 0))[0]
        row = 0
        while any(r == row and abs(px - x) < 22 for px, r in placed):
            row += 1
        placed.append((x, row))
        y = hi + (hi - lo) * (0.04 + 0.075 * row)
        ax.annotate(str(i), (c['step'], y), ha='center', va='center', fontsize=9, color=MUTED,
                    annotation_clip=False,
                    bbox=dict(boxstyle='circle,pad=0.25', fc='white', ec=REF, lw=1))


def elo_chart(data, path, size, log=False, portrait=False):
    gens = [g for g in data['generations'] if g['step']]
    changes = data['changes']
    fig = plt.figure(figsize=size, dpi=200 if not portrait else 100)
    if portrait:
        ax = fig.add_axes([0.11, 0.34, 0.85, 0.42])
    else:
        ax = fig.add_axes([0.07, 0.13, 0.9, 0.62])
    for i, net in enumerate(['10×128', '15×192']):
        part = [g for g in gens if g['network'] == net]
        xs = [g['step'] for g in part]
        ax.fill_between(xs, [g['elo'] - g['error'] for g in part], [g['elo'] + g['error'] for g in part],
                        color=SERIES[i], alpha=0.12, linewidth=0)
        ax.plot(xs, [g['elo'] for g in part], color=SERIES[i], linewidth=2.2, solid_capstyle='round',
                label=f"{net} network")
    last = gens[-1]
    ax.plot([last['step']], [last['elo']], 'o', color=SERIES[1], markersize=7, markeredgecolor='white',
            markeredgewidth=2, zorder=5)
    ax.annotate(f"gen {last['gen']}: {last['elo']:,.0f}", (last['step'], last['elo']),
                xytext=(-8, 12), textcoords='offset points', ha='right', fontsize=10, color=INK)
    first = gens[0]
    ax.annotate(f"gen 1: {first['elo']:,.0f}", (first['step'], first['elo']),
                xytext=(8, -4), textcoords='offset points', fontsize=10, color=INK)
    ax.set_xlim(400 if log else 0, last['step'] * 1.03)
    ax.set_ylim(0, 2600)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    style(ax, log)
    draw_changes(ax, changes)

    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles = [Line2D([], [], color=SERIES[0], lw=2.2, label='10×128 network'),
               Line2D([], [], color=SERIES[1], lw=2.2, label='15×192 network'),
               Line2D([], [], color=REF, lw=1.3, ls=(0, (6, 4)), label='change kept'),
               Patch(color=SPAN, alpha=0.3, label='trial, reverted')]

    title = 'Aldarion: Elo by training step'
    sub = ("Elo of every champion, fitted to 49,400 games against Stockfish, the material player and\n"
           "earlier champions, with Stockfish limited to 2000 = 2000. Band: ±1 standard error.")
    items = [f"{i}  {c['label']}" for i, c in enumerate(changes, 1)]
    if portrait:
        fig.text(0.06, 0.95, title, fontsize=26, weight='bold', va='top')
        fig.text(0.06, 0.905, "Elo of every champion, fitted to 49,400 games against Stockfish,\n"
                 "the material player and earlier champions, with Stockfish limited\n"
                 "to 2000 = 2000. Band: ±1 standard error.", fontsize=13, color=MUTED, va='top', linespacing=1.4)
        fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(0.06, 0.835), ncol=2, frameon=False,
                   fontsize=12, handlelength=1.6, columnspacing=1.4)
        for k, text in enumerate(items):
            fig.text(0.06, 0.255 - k * 0.03, text, fontsize=13, color=INK, va='top')
        fig.text(0.06, 0.03, 'Training steps on a log axis' if log else 'Training steps on a linear axis',
                 fontsize=11, color=MUTED)
    else:
        fig.text(0.07, 0.95, title, fontsize=17, weight='bold', va='top')
        fig.text(0.07, 0.885, sub, fontsize=10.5, color=MUTED, va='top', linespacing=1.4)
        if log:
            ax.legend(handles=handles, loc='upper left', frameon=False, fontsize=10)
        else:
            ax.legend(handles=handles, loc='lower left', bbox_to_anchor=(0.62, 0.04), frameon=False, fontsize=10)
        fig.text(0.07, 0.045, '     '.join(items[:4]), fontsize=9, color=MUTED)
        fig.text(0.07, 0.012, '     '.join(items[4:]), fontsize=9, color=MUTED)
    fig.savefig(path, facecolor='white')
    plt.close(fig)


def loss_chart(data, path, size, field, title, sub, log=False, portrait=False):
    # On a linear axis the first 20,000 steps would squash the rest; the log charts show them
    rows = [r for r in data['losses'] if r['step'] >= (1 if log else 20000) and r[field] is not None]
    fig = plt.figure(figsize=size, dpi=200 if not portrait else 100)
    ax = fig.add_axes([0.12, 0.3, 0.83, 0.48] if portrait else [0.08, 0.13, 0.89, 0.56])
    xs = [r['step'] for r in rows]
    ax.plot(xs, [r[field] for r in rows], color=SERIES[0], lw=2, label='training games')
    unseen = [(r['step'], r[f'unseen_{field}_avg5']) for r in rows if r.get(f'unseen_{field}_avg5') is not None]
    ax.plot([u[0] for u in unseen], [u[1] for u in unseen], color=SERIES[1], lw=2,
            label='newest games, not trained on yet (average of 5 checkpoints)')
    values = [r[field] for r in rows] + [r[f'unseen_{field}_avg5'] for r in rows if r.get(f'unseen_{field}_avg5')]
    pad = (max(values) - min(values)) * 0.06
    ax.set_ylim(min(values) - pad, max(values) + pad)
    ax.set_xlim(400 if log else 0, xs[-1] * 1.03)
    style(ax, log)
    draw_changes(ax, data['changes'])
    if portrait:
        fig.text(0.06, 0.95, title, fontsize=26, weight='bold', va='top')
        fig.text(0.06, 0.905, sub, fontsize=13, color=MUTED, va='top', linespacing=1.4)
        ax.legend(loc='upper left', bbox_to_anchor=(-0.08, 1.17), frameon=False, fontsize=12)
        items = [f"{i}  {c['label']}" for i, c in enumerate(data['changes'], 1)]
        for k, text in enumerate(items):
            fig.text(0.06, 0.215 - k * 0.028, text, fontsize=12.5, color=INK, va='top')
    else:
        fig.text(0.08, 0.95, title, fontsize=17, weight='bold', va='top')
        fig.text(0.08, 0.885, sub.replace('\n', ' '), fontsize=10.5, color=MUTED, va='top')
        fig.legend(*ax.get_legend_handles_labels(), loc='upper left', bbox_to_anchor=(0.075, 0.85), ncol=2,
                   frameon=False, fontsize=10)
        items = [f"{i}  {c['label']}" for i, c in enumerate(data['changes'], 1)]
        fig.text(0.08, 0.045, '     '.join(items[:4]), fontsize=9, color=MUTED)
        fig.text(0.08, 0.012, '     '.join(items[4:]), fontsize=9, color=MUTED)
    fig.savefig(path, facecolor='white')
    plt.close(fig)


def main():
    with open(os.path.join(ROOT, 'docs', 'progress.json')) as f:
        data = json.load(f)
    os.makedirs(OUT, exist_ok=True)
    wide, tall = (12, 6.6), (10.8, 13.5)
    elo_chart(data, os.path.join(OUT, 'elo_by_step.png'), wide)
    elo_chart(data, os.path.join(OUT, 'elo_by_step_log.png'), wide, log=True)
    elo_chart(data, os.path.join(OUT, 'elo_by_step_portrait.png'), tall, portrait=True)
    elo_chart(data, os.path.join(OUT, 'elo_by_step_log_portrait.png'), tall, log=True, portrait=True)
    policy = ('Policy loss', 'How well the network predicts where its search spends its visits\n'
                             '(cross-entropy, lower is better). Linear axis from step 20,000.')
    value = ('Value loss', 'How well the network predicts the game result (mean squared error,\n'
                           'lower is better). A gap between the lines means memorizing games.')
    for field, (title, sub) in (('policy', policy), ('value', value)):
        loss_chart(data, os.path.join(OUT, f'{field}_loss.png'), wide, field, title, sub)
        loss_chart(data, os.path.join(OUT, f'{field}_loss_portrait.png'), tall, field, title, sub, portrait=True)
        loss_chart(data, os.path.join(OUT, f'{field}_loss_log.png'), wide, field, title,
                   sub.replace('Linear axis from step 20,000.', 'All steps, on a log axis.'), log=True)
    print('\n'.join(sorted(os.listdir(OUT))))


if __name__ == '__main__':
    main()
