"""Read-only audit of the 2,500 archived trials and their paired reports.

Run from the repository root with .venv/bin/python -m vision_grasp.evaluation.verify_v2.
--batch v1 checks just one complete official batch, never a partial experiment.
Optional --live DIR [--replay DIR] also checks the recorded V2 demonstration.
No simulator or planning loop is started and no reports are regenerated on disk.
"""
import argparse
import csv
import json
from pathlib import Path

from vision_grasp.evaluation import benchmark_v2 as bench
from vision_grasp.evaluation.compare_versions import paired, summarize
from vision_grasp.evaluation.failure_analysis import classify

# Pin the study design independently of CLI defaults and archived manifests.
MAIN = ('static', 'translation', 'v10', 'v20', 'rotation', 'yaw1', 'yaw3',
        'combined', 'noise1', 'noise5', 'unreachable', 'blind')
NEGATIVE = ('unreachable', 'blind')
STUDY = {'v1': (MAIN, 100), 'full': (MAIN, 100),
         **{name: (('v20', 'yaw1'), 10) for name in
            ('guard', 'redundancy', 'timing', 'multi_seed', 'no_mpc')}}
STAGES = {'SEARCH', 'PLAN', 'TURN', 'MATCH', 'SYNC', 'APPROACH', 'CLOSE',
          'HOLD', 'RELEASE', 'RETREAT', 'LOST', 'DONE', 'ABORT'}
EARLY = 'premature contact before commanded closure'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def canonical(value):
    # Refuse NaN/Infinity even in nested diagnostics that are not aggregated.
    # Comparing serialized values also separates false from 0, true from 1.
    return json.dumps(value, sort_keys=True, allow_nan=False)


def equal(actual, expected, name):
    require(canonical(actual) == canonical(expected), f'{name} differs from raw records')


def check_episode(row, tag):
    """Reconstruct the physical verdict, including reasons on failed attempts."""
    cfg, events = row['config'], row['events']
    canonical(row)
    require(cfg['task'] == 'grasp' and type(row['success']) is bool, 'invalid grasp verdict')
    require(type(events) is list and type(row['unexpected_contacts']) is list,
            'events and contacts must be arrays')
    t = row['sim_s']
    require(0 <= t <= cfg['timeout'] + 1e-6, 'invalid episode duration')
    previous = 0.
    stages = []
    for e in events:
        require(e['stage'] in STAGES and isinstance(e['reason'], str) and
                previous <= e['t'] <= t, 'unordered or invalid state transitions')
        require(not stages or stages[-1] not in ('DONE','ABORT'), 'event after termination')
        previous = e['t']
        stages.append(e['stage'])
    end = stages[-1] if stages else 'SEARCH'
    terminal = end in ('ABORT','DONE')
    require(abs(t-(previous if terminal else cfg['timeout'])) <= 1e-6,
            'termination time inconsistent with events or timeout')
    require(row['attempts'] == stages.count('CLOSE'), 'incorrect closing attempt count')
    for key in ('hold_s', 'six_pad_s', 'longest_dropout_s', 'max_slip_mm',
                'max_rotation_drift_deg', 'peak_normal_N', 'first_100ms_sum_normal_impulse_Ns',
                'max_base_deg', 'sim_s'):
        require(type(row[key]) in (int,float) and row[key] >= 0, f'invalid {key}')
    hold = row['hold_s']
    require(row['six_pad_s'] + row['longest_dropout_s'] <= hold+1e-6 and hold <= t,
            'inconsistent six-pad durations')
    first = row['first_contact_s']
    require(first is None or 0 <= first <= t, 'invalid first contact time')
    if 'HOLD' in stages:
        locked = max(e['t'] for e in events if e['stage']=='HOLD')
        require(first is not None and first <= locked and 'CLOSE' in stages
                and events[stages.index('CLOSE')]['t'] < locked, 'invalid HOLD sequence')
        require(row['min_hold_N'] is not None and 0 <= row['min_hold_N'] <= row['peak_normal_N'],
                'invalid hold force')
        if end == 'DONE':
            require(stages[-2:] == ['HOLD','DONE'] and abs(t-locked-hold) <= 1e-6,
                    'HOLD interval differs from events')
    else:
        require(not hold and row['min_hold_N'] is None and end != 'DONE',
                'claimed hold or completion without HOLD')

    # Score.finish stores the terminal reason first, then the failed physical
    # criteria. A DONE event alone need not mean a verified successful grasp.
    reasons = []
    if end != 'DONE':
        reasons.append(events[-1]['reason'] if end == 'ABORT' else 'timeout or stopped in '+end)
    if hold < cfg['hold']-1e-6 or row['six_pad_s'] < .99*cfg['hold'] or row['longest_dropout_s'] > .05:
        reasons.append('insufficient verified six-pad hold')
    if row['max_slip_mm'] >= 3 or row['max_rotation_drift_deg'] >= 2:
        reasons.append('excessive relative drift')
    if row['peak_normal_N'] > cfg['max_force']:
        reasons.append('excessive force')
    if cfg['push'] and cfg['hold'] > 1.2 and row['test_impulse_Ns']/cfg['push'] < .14-1e-8:
        reasons.append('disturbance not completed')
    if row['unexpected_contacts'] or row['min_joint_margin_rad'] < 0:
        reasons.append('unexpected contact or arm limit violation')
    flags = classify(row)
    if tag != 'v1':
        # A pad reading in the first CLOSE tick came from the preceding solve.
        require(type(row['early_contact']) is bool and row['early_contact']==flags['early_contact'],
                'premature contact missing from V2 verdict')
        if row['early_contact']:
            reasons.append(EARLY)
        for key, enabled in (
            ('gradient_updates', tag in ('full','no_mpc','redundancy')),
            ('forecast_checks', tag in ('full','no_mpc','guard')),
            ('mpc_updates', tag == 'full'),
        ):
            count = row[key]
            require(type(count) is int and count >= 0 and
                    (enabled or count == 0) and (not row['success'] or not enabled or count > 0),
                    f'{key} disagrees with the claimed variant')
    require(row['failure'] == reasons and row['success'] == (not reasons),
            f'inconsistent verdict, expected failure={reasons!r}')
    if row['success']:
        require(first is not None and row['peak_normal_N'] >= cfg['min_force'],
                'no physical grasp evidence')
    case = row.get('case')
    if case in NEGATIVE:
        require(flags['safe_refusal'] and not row['attempts'] and not row['intercepts']
                and row['test_impulse_Ns']==0 and row['min_joint_margin_rad']>=0,
                'negative control was not safely refused')
        if case == 'blind':
            require(not row['receiver'].get('accepted') and not row['receiver'].get('received'),
                    'blind control received vision')
        # V1 waits in SEARCH until timeout on a blind stream. V2 should abort
        # deliberately, which is a different outcome from a clean timeout.
        if tag == 'full' or case == 'unreachable':
            require(flags['clean_abort'], 'negative control timed out instead of aborting')
    return flags


def check_batch(root, tag, spec):
    cases, seeds = spec
    folder = Path(root)/tag
    requested = bench.design(tag, cases, first=0, seeds=seeds)
    # The loader checks source digests, exact cases/seeds, immutable V1 prefix,
    # per-seed config and physical thresholds. Never accept an incomplete file.
    meta, rows = bench.read_batch(folder, requested=requested)
    if any('variant' not in row for row in rows):
        require(tag=='v1' and 'legacy_sha256' in meta, 'unverified legacy V1 data')
    for row in rows:
        try:
            check_episode(row, tag)
        except (ValueError, KeyError, TypeError, IndexError) as exc:
            raise ValueError(f"{tag}/{row['case']}/{row['seed']}: {exc}") from exc
    summary = summarize(rows)
    equal(read(folder/'summary.json'), summary, folder/'summary.json')
    positive = [s for name,s in summary.items() if name not in NEGATIVE]
    negative = [s for name,s in summary.items() if name in NEGATIVE]
    counts = dict(trials=len(rows), source_sha256=meta['source_sha256'],
                  grasp_trials=sum(s['n'] for s in positive),
                  grasp_successes=sum(s['passed'] for s in positive),
                  negative_trials=sum(s['n'] for s in negative),
                  safe_refusals_negative=sum(s['counts']['safe_refusal'] for s in negative),
                  active_aborts_negative=sum(s['counts']['clean_abort'] for s in negative),
                  early_contacts=sum(s['counts']['early_contact'] for s in summary.values()),
                  passed_by_case={k:s['passed'] for k,s in summary.items()})
    return meta, rows, summary, counts


def csv_expected(ref, tag, case, group):
    """Reconstruct one display row from the matched contingency tables."""
    s = group['success']
    fields = dict(reference=ref, candidate=tag, case=case, n=group['n'],
                  success_a=s['both']+s['only_a'], success_b=s['both']+s['only_b'],
                  only_a=s['only_a'], only_b=s['only_b'], delta_pp=s['delta_pp'], p_exact=s['p_exact'])
    for label, key in (('early','early_contact'),('abort','aborted'),('clean_abort','clean_abort'),
                       ('safe_refusal','safe_refusal'),('timeout','timeout')):
        table = group[key]
        for side in 'ab':
            fields[label+'_'+side] = table['both'] + table['only_'+side]
    for prefix, key, unit in (('peak','peak_normal_N','N'),('slip','max_slip_mm','mm')):
        values = group['paired_delta'][key]
        fields[prefix+'_paired_n'] = values['n']
        fields[prefix+'_delta_median_'+unit] = values['p50']
    return {k: '' if v is None else str(v) for k,v in fields.items()}


def check_reports(root, manifests, groups, data):
    report = dict(manifests=manifests, groups=groups)
    csv_rows, pair_counts = {}, {}
    for reference in ('v1','full'):
        pairs = report['versus_'+reference] = {}
        for tag, trials in data.items():
            if tag == 'v1' or tag == reference:
                continue
            # paired checks the configuration on each (case, seed), including
            # the ten-seed overlap between each ablation and the full method.
            pairs[tag] = paired(data[reference], trials)
            for case,g in pairs[tag].items():
                csv_rows[reference,tag,case] = csv_expected(reference,tag,case,g)
        pair_counts[reference] = sum(g['n'] for cases in pairs.values() for g in cases.values())
    equal(read(root/'comparison.json'), report, 'comparison.json')
    with (root/'comparison.csv').open(encoding='utf-8-sig', newline='') as source:
        table = csv.DictReader(source)
        require(len(table.fieldnames or []) == len(next(iter(csv_rows.values()))), 'bad CSV columns')
        for r in table:
            key = r['reference'],r['candidate'],r['case']
            require(r == csv_rows.pop(key,None), f'duplicate, unknown or stale CSV record {key}')
    require(not csv_rows, 'missing comparison.csv rows')
    return pair_counts


def verify(root=bench.BASE, batch=None):
    """Verify one frozen batch, or every batch including both comparison exports."""
    root = Path(root)
    manifests, data, groups, counts = {}, {}, {}, {}
    tags = (batch,) if batch else STUDY
    for tag in tags:
        manifests[tag], data[tag], groups[tag], counts[tag] = check_batch(root,tag,STUDY[tag])
    result = dict(scope=batch or 'complete study', batches=counts,
                  trials=sum(c['trials'] for c in counts.values()))
    if batch is None:
        result['paired_with'] = check_reports(root,manifests,groups,data)
    return result


def check_live(live, replay=None):
    """Check message identity and optionally exact state replay, not wall times."""
    import numpy as np
    live = Path(live)
    summary = read(live/'summary.json')
    require(summary['variant']=='full' and summary['config']['mode']=='zmq' and
            summary['async_planning'] and check_episode(summary,'full')['success'],
            'no verified live V2 grasp')
    sent = [json.loads(line) for line in (live/'sent.jsonl').read_text().splitlines()]
    used = [json.loads(line) for line in (live/'observations.jsonl').read_text().splitlines()]
    by_seq = {msg['seq']:msg for msg in sent}
    require(len(by_seq)==len(sent) and len(used)==summary['receiver']['received'] and
            0 < summary['receiver']['accepted'] <= len(used), 'inconsistent input counts')
    for msg in used:
        arrival = msg.pop('arrival_ns')
        require(arrival >= msg['capture_ns'] and by_seq.pop(msg['seq'],None) == msg,
                'duplicate, missing or modified vision packet')
    result = dict(sent=len(sent), received=len(used), accepted=summary['receiver']['accepted'])
    if replay:
        replay = Path(replay)
        r = read(replay/'summary.json')
        require(r['config']['mode']=='replay' and r['variant']=='full' and
                check_episode(r,'full')['success'], 'invalid replay verdict')
        equal(r['events'],summary['events'],'replay events')
        with np.load(live/'trajectory.npz',allow_pickle=False) as x, \
                np.load(replay/'trajectory.npz',allow_pickle=False) as y:
            n = round(summary['sim_s']/summary['config']['sample_s'])+1
            for key in ('t','qpos','load','stage'):
                require(len(x[key])==n and np.array_equal(x[key],y[key]),
                        'replay trajectory mismatch: '+key)
            result.update(samples=n, replay_identical=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=bench.BASE)
    parser.add_argument('--batch', choices=STUDY, help='verify just this official batch, excluding comparisons')
    parser.add_argument('--live', type=Path, help='also verify a successful V2 live run')
    parser.add_argument('--replay', type=Path, help='compare --live with its replay')
    args = parser.parse_args()
    if args.replay and not args.live:
        parser.error('--replay requires --live')
    try:
        result = verify(args.root,args.batch)
        if args.live:
            result['live'] = check_live(args.live,args.replay)
    except (OSError, ValueError, KeyError, TypeError, IndexError, OverflowError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
