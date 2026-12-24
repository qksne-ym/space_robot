"""Compare only trials with matching scenario, sensor seed and configuration."""
import argparse
from collections import defaultdict
import csv
import math
from pathlib import Path

import numpy as np

from vision_grasp.evaluation.benchmark_v2 import (
    BASE, CASES, VARIANTS, NEGATIVE, read_batch, save)
from vision_grasp.evaluation.failure_analysis import classify, first_time, planning_diagnostics, reasons

FLAGS = ('success', 'early_contact', 'aborted', 'clean_abort', 'timeout',
         'safe_refusal', 'unexpected', 'contacted', 'closed')
# Point-estimate goals from the experiment proposal. Other scenarios are probes.
TARGETS = dict(static=1., translation=1., rotation=1., v10=.95, v20=.9,
               yaw1=.9, noise1=.95)


def wilson(k, n):
    """95% single-scenario score interval for a binomial proportion."""
    if not 0 <= k <= n or n == 0:
        raise ValueError('Expected 0 <= k <= n and n > 0')
    z = 1.959963984540054
    p = k / n
    center = p + z*z / (2*n)
    margin = z * math.sqrt((p*(1-p) + z*z/(4*n))/n)
    denom = 1 + z*z/n
    return [0. if k == 0 else (center-margin)/denom, 1. if k == n else (center+margin)/denom]


def exact_p(gain, loss):
    """Unadjusted two-sided exact McNemar test on discordant pairs."""
    n = gain + loss
    tail = sum(math.comb(n, k) for k in range(min(gain, loss)+1))
    return min(1., (2*tail)/(1 << n))


def stats(values):
    values = [v for v in values if v is not None]
    if not values:
        return {'n': 0, 'p50': None, 'p95': None, 'max': None}
    if not np.isfinite(values).all():
        raise ValueError('Non-finite trial metric')
    q = np.percentile(values, [50, 95, 100])
    return dict(n=len(values), p50=float(q[0]), p95=float(q[1]), max=float(q[2]))


def observables(row):
    """Do not turn a missing contact into a low force or a zero slip."""
    contact = row['first_contact_s'] is not None or row['peak_normal_N'] > 0
    monitor = row.get('forecast_checks', 0) > 0
    return dict(min_approach_sigma=row.get('min_approach_sigma'),
                max_approach_radial_mm=row.get('max_approach_radial_mm') if monitor else None,
                pause_s=row.get('pause_ticks', 0)*row['config']['sample_s'] if monitor else None,
                peak_normal_N=row['peak_normal_N'] if contact else None,
                max_slip_mm=row['max_slip_mm'] if row['hold_s'] > 0 else None,
                first_contact_s=row['first_contact_s'], close_s=first_time(row, 'CLOSE'),
                sim_s=row['sim_s'], success_s=row['sim_s'] if row['success'] else None,
                max_base_deg=row['max_base_deg'], min_joint_margin_rad=row['min_joint_margin_rad'],
                first_100ms_sum_normal_impulse_Ns=(
                    row['first_100ms_sum_normal_impulse_Ns']
                    if row['first_contact_s'] is not None else None))


def index(rows):
    out = {(r['case'], r['seed']): r for r in rows}
    if len(out) != len(rows):
        raise ValueError('Duplicate case/seed')
    return out


def summarize(rows):
    index(rows)
    grouped = defaultdict(list)
    for r in rows:
        grouped[r['case']].append(r)
    report = {}
    for case in sorted(grouped, key=lambda k: CASES.index(k) if k in CASES else len(CASES)):
        group = sorted(grouped[case], key=lambda r: r['seed'])
        f = [classify(r) for r in group]
        obs = [observables(r) for r in group]
        n = len(group)
        counts = {k: sum(bool(x[k]) for x in f) for k in FLAGS}
        rates = {k: val/n for k, val in counts.items()}
        interval = {k: wilson(val, n) for k, val in counts.items()}
        report[case] = dict(n=n, passed=counts['success'], fraction=rates['success'],
                            counts=counts, rates=rates, ci95=interval,
                            goal=TARGETS.get(case), negative_control=case in NEGATIVE,
                            metrics={k: stats(o[k] for o in obs) for k in obs[0]},
                            failed_seeds=[r['seed'] for r in group if not r['success']],
                            failures=reasons(group), planning=planning_diagnostics(group))
    return report


def paired(a, b):
    """All trials in b need a baseline. Extra baseline trials do not vote."""
    old, new = index(a), index(b)
    missing = new.keys() - old.keys()
    if missing:
        raise ValueError(f'Missing reference trial {min(missing)}')
    groups = defaultdict(list)
    for key, r in sorted(new.items()):
        if old[key]['config'] != r['config']:
            raise ValueError(f'Unpaired experiment design {key}')
        groups[key[0]].append((old[key], r))
    out = {}
    for case, group in groups.items():
        n = len(group)
        flags = [(classify(x), classify(y)) for x, y in group]
        summary = dict(n=n, seeds=[y['seed'] for x, y in group])
        for name in FLAGS:
            both = sum(bool(x[name] and y[name]) for x, y in flags)
            gain = sum(bool(not x[name] and y[name]) for x, y in flags)
            loss = sum(bool(x[name] and not y[name]) for x, y in flags)
            summary[name] = dict(neither=n-both-gain-loss, both=both, only_a=loss,
                                 only_b=gain, delta_pp=100*(gain-loss)/n,
                                 p_exact=exact_p(gain, loss))
        values = [(observables(x), observables(y)) for x, y in group]
        summary['paired_delta'] = {
            k: stats(y[k]-x[k] for x, y in values if x[k] is not None and y[k] is not None)
            for k in values[0][0]}
        out[case] = summary
    return out


def compare(root=BASE, variants=None):
    root = Path(root)
    names = list(variants or (v for v in VARIANTS if (root / v / 'manifest.json').exists()))
    if 'v1' not in names or len(set(names)) < 2:
        raise ValueError('Include v1 and at least one candidate in the comparison')
    manifests, data = {}, {}
    for tag in names:
        manifests[tag], data[tag] = read_batch(root / tag)
        if manifests[tag]['variant'] != tag:
            raise ValueError('Mislabeled trial directory: ' + tag)
    summaries = {tag: summarize(rows) for tag, rows in data.items()}
    pairs = {tag: paired(data['v1'], data[tag]) for tag in names if tag != 'v1'}
    # A=full and B=ablation on identical seeds. This prevents a 10/100 mix.
    direct = ({tag: paired(data['full'], data[tag]) for tag in names if tag not in ('v1', 'full')}
              if 'full' in names else {})
    report = dict(manifests=manifests, groups=summaries, versus_v1=pairs, versus_full=direct)
    return report, data


def write_report(root, report):
    save(root / 'comparison.json', report)
    with (root / 'comparison.csv').open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['reference', 'candidate', 'case', 'n', 'success_a', 'success_b',
                    'only_a', 'only_b', 'delta_pp', 'p_exact', 'early_a', 'early_b',
                    'abort_a', 'abort_b', 'clean_abort_a', 'clean_abort_b',
                    'safe_refusal_a', 'safe_refusal_b', 'timeout_a', 'timeout_b',
                    'peak_paired_n', 'peak_delta_median_N', 'slip_paired_n', 'slip_delta_median_mm'])
        for ref in ('v1', 'full'):
            for tag, cases in report['versus_' + ref].items():
                for name, case in cases.items():
                    s = case['success']
                    vals = [case[k]['both'] + case[k][side] for k in (
                        'early_contact', 'aborted', 'clean_abort', 'safe_refusal', 'timeout')
                            for side in ('only_a', 'only_b')]
                    deltas = [case['paired_delta'][k][field]
                              for k in ('peak_normal_N', 'max_slip_mm') for field in ('n', 'p50')]
                    w.writerow([ref, tag, name, case['n'], s['both'] + s['only_a'],
                                s['both'] + s['only_b'], s['only_a'], s['only_b'],
                                s['delta_pp'], s['p_exact'], *vals, *deltas])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=BASE)
    p.add_argument('--variants', nargs='+', choices=VARIANTS,
                   help='default all present variants, include v1')
    args = p.parse_args()
    report, _ = compare(args.root, args.variants)
    write_report(args.root, report)
    for tag, cases in report['versus_v1'].items():
        print(tag, {k: (v['success']['only_b'], v['success']['only_a'], v['n'])
                    for k, v in cases.items()}, '(only candidate, only V1, paired)')
    print(args.root / 'comparison.json', args.root / 'comparison.csv')


if __name__ == '__main__':
    main()
