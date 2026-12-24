"""Attribute the first protective transition separately from the final verdict."""

import argparse
from collections import Counter
import json
from pathlib import Path


def first_time(row, stage):
    return next((e['t'] for e in row['events'] if e['stage'] == stage), None)


def classify(row):
    """Return independent flags. A retry can succeed despite an early contact.

    Touch comes from the preceding physics step. A contact observed on the
    first CLOSE tick therefore predates the first close command. The V1 log
    records only the first physical pad pair contact plus FSM safety events.
    """
    events = row['events']
    end = events[-1]['stage'] if events else 'SEARCH'
    close = first_time(row, 'CLOSE')
    contact = row['first_contact_s']
    early = (bool(row.get('early_contact')) or
             (contact is not None and (close is None or contact <= close)) or
             any(e['reason'] in ('premature contact', 'pad contact before alignment')
                 for e in events))
    aborted = end == 'ABORT'
    timeout = not row['success'] and end not in ('DONE', 'ABORT')
    unexpected = bool(row['unexpected_contacts'])
    clean = not (unexpected or early or contact is not None or
                 row['peak_normal_N'] > 0 or close is not None)
    # 'insufficient verified six-pad hold' often follows a rejection in
    # SEARCH. Keep the originating event and the evaluator's first reason.
    terminal = row['failure'][0] if row['failure'] else None
    prior = 'SEARCH'
    trigger = trigger_stage = None
    for e in events:
        if e['stage'] in ('ABORT', 'RELEASE'):
            trigger, trigger_stage = e['reason'], prior
            break
        prior = e['stage']
    return dict(success=row['success'], early_contact=early, aborted=aborted,
                timeout=timeout, unexpected=unexpected, contacted=contact is not None,
                closed=close is not None, clean_abort=aborted and clean,
                safe_refusal=(aborted or timeout) and clean,
                stage=end, close_s=close, terminal=terminal,
                trigger=trigger or terminal, trigger_stage=trigger_stage or end)


def reasons(rows):
    failed = [classify(r) for r in rows if not r['success']]
    return {k: dict(Counter(f[k] for f in failed).most_common())
            for k in ('trigger_stage', 'trigger', 'terminal')}


def planning_diagnostics(rows):
    """Counts refer to planning requests or candidates, not episode failures."""
    jobs = [job for r in rows for job in r.get('planning_jobs', [])]
    rejected, chosen = Counter(), Counter()
    for job in jobs:
        rejected.update(job.get('rejected', {}))
        if job.get('selected') and not job.get('discarded'):
            chosen[job['selected']['seed']] += 1
    return dict(jobs=len(jobs), no_candidate=sum(not j.get('selected') for j in jobs),
                discarded=sum(bool(j.get('discarded')) for j in jobs),
                selected_branches=dict(chosen.most_common()),
                rejected_candidates=dict(rejected.most_common()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path, help='benchmark directory or trials.jsonl')
    parser.add_argument('--case', help='restrict to a case such as v20')
    parser.add_argument('--seed', type=int, help='also show the event sequence for this seed')
    args = parser.parse_args()
    path = args.path / 'trials.jsonl' if args.path.is_dir() else args.path
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    selected = [r for r in rows if (args.case is None or args.case == r['case'])
                and (args.seed is None or args.seed == r['seed'])]
    if not selected:
        parser.error('No matching trials')
    report = {}
    for case in sorted({r['case'] for r in selected}):
        group = [r for r in selected if r['case'] == case]
        report[case] = dict(n=len(group), failed=sum(not r['success'] for r in group),
                            planning=planning_diagnostics(group), **reasons(group))
        if args.seed is not None:
            r, = group
            report[case].update(classify(r), events=r['events'], first_contact_s=r['first_contact_s'])
    print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
