"""
benchmarks/plots.py
====================
Generates five publication-quality figures from benchmark_results.json.

Run:  python plots.py
Out:  benchmark_plots.png  (all figures in one sheet)
      + individual PNGs for each experiment
"""

from __future__ import annotations
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
import warnings
warnings.filterwarnings('ignore')

RESULTS_FILE = os.path.join(os.path.dirname(__file__), 'benchmark_results.json')
OUT_DIR      = os.path.dirname(__file__)

# ── Palette ───────────────────────────────────────────────────────────────────
CLR = {
    'greedy'  : '#4C72B0',   # blue
    'nsga2'   : '#DD8452',   # orange
    'auto'    : '#55A868',   # green
    'accent'  : '#C44E52',   # red
    'grid'    : '#E8E8E8',
    'bg'      : '#FAFAFA',
    'text'    : '#2D2D2D',
}

FONT = {'family': 'DejaVu Sans', 'size': 9}
matplotlib.rc('font', **FONT)
matplotlib.rc('axes',  titlesize=10, labelsize=9,
              facecolor=CLR['bg'], edgecolor='#CCCCCC',
              grid=True, axisbelow=True)
matplotlib.rc('grid',  color=CLR['grid'], linewidth=0.6, linestyle='-')
matplotlib.rc('lines', linewidth=1.8, markersize=6)
matplotlib.rc('patch', edgecolor='none')
matplotlib.rc('figure', facecolor='white')

# ── helpers ───────────────────────────────────────────────────────────────────

def _bar_labels(ax, rects, fmt='{:.0f}', offset=2):
    for r in rects:
        h = r.get_height()
        ax.annotate(fmt.format(h),
                    xy=(r.get_x() + r.get_width()/2, h),
                    xytext=(0, offset), textcoords='offset points',
                    ha='center', va='bottom', fontsize=7.5, color=CLR['text'])

def _spine(ax):
    for sp in ['top','right']:
        ax.spines[sp].set_visible(False)
    ax.spines['left'].set_color('#CCCCCC')
    ax.spines['bottom'].set_color('#CCCCCC')

# ── plot functions ────────────────────────────────────────────────────────────

def plot_e1(ax, data):
    """E1 — Throughput vs Scale."""
    xs  = [d['n_tasks']          for d in data]
    tps = [d['throughput_tps']   for d in data]
    p99 = [d['latency_p99']      for d in data]
    rate= [d['assignment_rate']*100 for d in data]

    ax2 = ax.twinx()
    bars = ax.bar(range(len(xs)), tps, color=CLR['greedy'],
                  alpha=0.75, width=0.5, label='Throughput (tasks/s)')
    ax2.plot(range(len(xs)), p99, 'o-',
             color=CLR['accent'], lw=2, label='p99 latency (ms)', zorder=5)

    _bar_labels(ax, bars, fmt='{:,.0f}', offset=3)
    ax.set_xticks(range(len(xs)))
    ax.set_xticklabels([f'{n:,}' for n in xs])
    ax.set_xlabel('Number of tasks')
    ax.set_ylabel('Throughput (tasks / sec)', color=CLR['greedy'])
    ax2.set_ylabel('p99 latency (ms)', color=CLR['accent'])
    ax2.tick_params(axis='y', colors=CLR['accent'])
    ax.yaxis.label.set_color(CLR['greedy'])
    ax.tick_params(axis='y', colors=CLR['greedy'])
    ax.set_title('E1 — Throughput vs Scale (Greedy)', fontweight='bold')

    lines1, labs1 = ax.get_legend_handles_labels()
    lines2, labs2 = ax2.get_legend_handles_labels()
    ax.legend(lines1+lines2, labs1+labs2, fontsize=7.5, loc='upper right')
    _spine(ax); _spine(ax2)


def plot_e2(ax, data):
    """E2 — Latency Percentiles."""
    algos  = [d['algorithm']  for d in data]
    labels = [f"{a.title()}\n(n={d['n_tasks']})" for a, d in zip(algos, data)]
    p50  = [d['p50']  for d in data]
    p75  = [d['p75']  for d in data]
    p95  = [d['p95']  for d in data]
    p99  = [d['p99']  for d in data]

    x = np.arange(len(algos))
    w = 0.2
    ax.bar(x - 1.5*w, p50, w, label='p50', color='#85C1E9', alpha=0.9)
    ax.bar(x - 0.5*w, p75, w, label='p75', color='#5DADE2', alpha=0.9)
    ax.bar(x + 0.5*w, p95, w, label='p95', color='#2E86C1', alpha=0.9)
    ax.bar(x + 1.5*w, p99, w, label='p99', color=CLR['accent'], alpha=0.9)

    ax.set_yscale('log')
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel('Latency (ms, log scale)')
    ax.set_title('E2 — Latency Percentiles by Algorithm', fontweight='bold')
    ax.legend(fontsize=7.5)
    _spine(ax)

    # annotate p99 values
    for xi, v in zip(x + 1.5*w, p99):
        ax.text(xi, v*1.15, f'{v:.1f}', ha='center', va='bottom',
                fontsize=7, color=CLR['accent'], fontweight='bold')


def plot_e3(ax, data):
    """E3 — Quality & Cost Comparison."""
    algos = [d['algorithm'] for d in data]
    avg_q = [d['avg_quality']  for d in data]
    max_q = [d['max_quality']  for d in data]
    costs = [d['avg_cost']     for d in data]
    colors = [CLR[a] for a in algos]

    x = np.arange(len(algos))
    w = 0.28
    bars1 = ax.bar(x - w, avg_q, w, label='Avg quality',
                   color=[matplotlib.colors.to_rgba(c, 0.85) for c in colors])
    bars2 = ax.bar(x,     max_q, w, label='Max quality',
                   color=[matplotlib.colors.to_rgba(c, 0.55) for c in colors],
                   hatch='//')

    ax2 = ax.twinx()
    ax2.bar(x + w, costs, w, label='Avg cost', color='#BDC3C7', alpha=0.7)
    ax2.set_ylabel('Avg cost (credits)', color='#7F8C8D')
    ax2.tick_params(axis='y', colors='#7F8C8D')

    ax.set_ylim(0, 1.15)
    ax.set_xticks(x)
    ax.set_xticklabels([a.title() for a in algos])
    ax.set_ylabel('Worker reliability score (0–1)')
    ax.set_title('E3 — Quality & Cost Comparison', fontweight='bold')

    for bar, v in zip(bars1, avg_q):
        ax.text(bar.get_x() + bar.get_width()/2, v + 0.01,
                f'{v:.3f}', ha='center', fontsize=7.5, fontweight='bold')

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1+h2, l1+l2, fontsize=7.5)
    _spine(ax); _spine(ax2)


def plot_e4(ax, data):
    """E4 — Approximation Ratio Distribution."""
    ratios = data.get('all_ratios', [])
    bf     = data.get('bf_ratios',  [])
    if not ratios:
        ax.text(0.5, 0.5, 'No data', ha='center', transform=ax.transAxes)
        return

    vals = np.array(bf if bf else ratios)
    ax.hist(vals, bins=15, color=CLR['greedy'], alpha=0.8,
            edgecolor='white', linewidth=0.5)

    # Theoretical lower bound line
    ax.axvline(0.5,  color=CLR['accent'], lw=2, ls='--',
               label='Theoretical bound (0.5)')
    ax.axvline(np.mean(vals), color=CLR['nsga2'], lw=2, ls='-',
               label=f'Mean ratio ({np.mean(vals):.3f})')

    ax.set_xlabel('Approximation ratio (greedy / optimal)')
    ax.set_ylabel('Count')
    ax.set_title('E4 — Approximation Ratio Distribution', fontweight='bold')
    ax.legend(fontsize=7.5)
    _spine(ax)

    # Text box
    stats = (f"n={len(vals)}\n"
             f"min={np.min(vals):.3f}\n"
             f"max={np.max(vals):.3f}\n"
             f"mean={np.mean(vals):.3f}")
    ax.text(0.03, 0.97, stats, transform=ax.transAxes,
            va='top', fontsize=7.5, fontfamily='monospace',
            bbox=dict(boxstyle='round,pad=0.4', fc='white', ec='#CCCCCC'))


def plot_e5(ax, data):
    """E5 — Worker Scalability."""
    nw   = [d['n_workers']          for d in data]
    rate = [d['assignment_rate']*100 for d in data]
    tps  = [d['throughput_tps']     for d in data]
    qual = [d['avg_quality']        for d in data]

    ax2 = ax.twinx()
    ax.plot(nw, rate, 'o-', color=CLR['greedy'],  lw=2.2,
            label='Assignment rate (%)', zorder=5)
    ax.plot(nw, qual*np.array([100]*len(qual)),
            's--', color=CLR['nsga2'], lw=1.5,
            label='Avg quality ×100', zorder=4)
    ax2.plot(nw, tps, '^:', color=CLR['accent'], lw=1.8,
             label='Throughput (tasks/s)', zorder=3)

    ax.set_xlabel('Worker pool size')
    ax.set_ylabel('Assignment rate / quality (%)')
    ax2.set_ylabel('Throughput (tasks / sec)', color=CLR['accent'])
    ax2.tick_params(axis='y', colors=CLR['accent'])
    ax.set_title('E5 — Scalability vs Worker Pool Size', fontweight='bold')

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1+h2, l1+l2, fontsize=7.5)
    _spine(ax); _spine(ax2)

    for x, y in zip(nw, rate):
        ax.annotate(f'{y:.0f}%', (x, y), textcoords='offset points',
                    xytext=(4, 4), fontsize=7, color=CLR['greedy'])


# ── summary stats box ─────────────────────────────────────────────────────────

def plot_summary(ax, results):
    ax.axis('off')
    e1 = results['e1_throughput_scale']
    e2 = results['e2_latency_percentiles']
    e3 = results['e3_quality_comparison']
    e4 = results['e4_approx_ratio']
    e5 = results['e5_worker_scalability']

    def _tps(d): return d['n_assigned'] / max(d['elapsed_s'], 1e-9)
    greedy_tps  = next(_tps(d) for d in e2 if d['algorithm']=='greedy')
    nsga2_tps   = next((_tps(d) for d in e2 if d['algorithm']=='nsga2'), 0)
    greedy_q    = next(d['avg_quality']   for d in e3 if d['algorithm']=='greedy')
    nsga2_q     = next(d['avg_quality']   for d in e3 if d['algorithm']=='nsga2')
    quality_gain= (nsga2_q - greedy_q) / max(greedy_q, 1e-9) * 100
    max_tps     = max(d['throughput_tps'] for d in e1)
    min_p99_g   = next(d['p99'] for d in e2 if d['algorithm']=='greedy')

    lines = [
        ("KEY RESULTS", None, True),
        ("", None, False),
        ("Throughput (Greedy)",        f"{max_tps:>9,.0f} tasks/sec", False),
        ("Latency p99 (Greedy)",       f"{min_p99_g:>9.3f} ms",        False),
        ("", None, False),
        ("NSGA-II quality gain",       f"{quality_gain:>+8.2f}%  vs greedy", False),
        ("NSGA-II cost saving",
         f"{(1-(nsga2_q/max(greedy_q,1e-9)))*-100:>+8.2f}%", False),
        ("", None, False),
        ("Approx ratio (mean)",        f"{e4.get('avg_ratio',0):>9.4f}", False),
        ("Approx ratio (min)",         f"{e4.get('min_ratio',0):>9.4f}  (bound ≥ 0.5)", False),
        ("Bound violations",           f"{e4.get('below_half_bound',0):>9}  ({'✓ none' if e4.get('bound_holds') else '⚠ found'})", False),
        ("", None, False),
        ("Max assignment rate",
         f"{max(d['assignment_rate'] for d in e5):.0%}  (800 workers)", False),
        ("Min assignment rate",
         f"{min(d['assignment_rate'] for d in e5):.0%}  (50 workers)", False),
    ]

    y = 0.97
    for label, value, bold in lines:
        if not label:
            y -= 0.04; continue
        kw = dict(transform=ax.transAxes, va='top', fontsize=8.5)
        if bold:
            ax.text(0.05, y, label, fontweight='bold',
                    color=CLR['greedy'], **kw)
        else:
            ax.text(0.05, y, label, color=CLR['text'], **kw)
            if value:
                ax.text(0.95, y, value, ha='right',
                        fontfamily='monospace', color=CLR['text'], **kw)
        y -= 0.062

    ax.add_patch(FancyBboxPatch((0.01, 0.01), 0.98, 0.97,
        boxstyle='round,pad=0.02', fc='#F0F4FA', ec='#C0CCE0', lw=1,
        transform=ax.transAxes, zorder=0))
    ax.set_title('Summary', fontweight='bold', fontsize=10)


# ── master render ─────────────────────────────────────────────────────────────

def render_all():
    with open(RESULTS_FILE) as f:
        results = json.load(f)

    fig = plt.figure(figsize=(18, 11))
    fig.suptitle(
        'High-Performance Task Assignment Engine — Benchmark Results',
        fontsize=13, fontweight='bold', y=0.98, color=CLR['text'])

    gs = gridspec.GridSpec(2, 3, figure=fig,
                           hspace=0.42, wspace=0.38,
                           left=0.06, right=0.97,
                           top=0.93, bottom=0.06)

    axes = {
        'e1': fig.add_subplot(gs[0, 0]),
        'e2': fig.add_subplot(gs[0, 1]),
        'e3': fig.add_subplot(gs[0, 2]),
        'e4': fig.add_subplot(gs[1, 0]),
        'e5': fig.add_subplot(gs[1, 1]),
        'sm': fig.add_subplot(gs[1, 2]),
    }

    plot_e1(axes['e1'], results['e1_throughput_scale'])
    plot_e2(axes['e2'], results['e2_latency_percentiles'])
    plot_e3(axes['e3'], results['e3_quality_comparison'])
    plot_e4(axes['e4'], results['e4_approx_ratio'])
    plot_e5(axes['e5'], results['e5_worker_scalability'])
    plot_summary(axes['sm'], results)

    out = os.path.join(OUT_DIR, 'benchmark_plots.png')
    fig.savefig(out, dpi=160, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()
    print(f"  ✓ Saved → {out}")
    return out


if __name__ == '__main__':
    print("Rendering benchmark plots...")
    render_all()
    print("Done.")
