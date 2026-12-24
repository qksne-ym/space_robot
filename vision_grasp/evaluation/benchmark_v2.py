"""Paired Monte Carlo benchmark for the frozen V1 and the V2 alternatives.

Run from the project root. Each variant owns its own manifest and append-only
trials.jsonl. Resume validates the code, the design and every completed trial.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
import fcntl
import hashlib
import json
import os
from pathlib import Path

os.environ['OPENBLAS_NUM_THREADS'] = '1'
from vision_grasp.config.settings import SCENE
from vision_grasp.evaluation import campaign

PACKAGE = Path(__file__).resolve().parents[1]
BASE = PACKAGE / 'results' / 'v2'
CASES = ('static', 'translation', 'v10', 'v20', 'rotation', 'yaw1', 'yaw3',
         'combined', 'noise1', 'noise5', 'unreachable', 'blind')
NEGATIVE = ('unreachable', 'blind')
ABLATIONS = ('guard', 'redundancy', 'timing', 'multi_seed', 'no_mpc')
VARIANTS = ('v1', 'full', *ABLATIONS)
CONFIGS = {**campaign.cases(), **campaign.cases(True)}


def digest(variant):
    """V1 keeps its archived fingerprint. V2 includes controller additions."""
    if variant == 'v1':
        return campaign.digest()
    if variant not in VARIANTS:
        raise ValueError('Unknown variant: ' + variant)
    sources = [p for p in PACKAGE.rglob('*.py')
               if p.relative_to(PACKAGE).parts[0] not in
               ('evaluation', 'tests', 'tools', 'docs', 'results')]
    sources.extend((PACKAGE / 'evaluation' / 'metrics.py', SCENE,
                    PACKAGE.parent / 'check' / 'model.py',
                    PACKAGE.parent / 'check' / 'bridge.cpp'))
    h = hashlib.sha256()
    for path in sorted(sources):
        h.update(str(path.relative_to(PACKAGE.parent)).encode() + b'\0')
        h.update(hashlib.sha256(path.read_bytes()).digest())
    return h.hexdigest()


def design(variant, cases=None, first=0, seeds=None):
    short = variant in ABLATIONS
    names = list(cases if cases is not None else (('v20', 'yaw1') if short else CASES))
    n = seeds if seeds is not None else (10 if short else 100)
    if (not names or not set(names) <= CONFIGS.keys() or len(names) != len(set(names))
            or type(first) is not int or first < 0 or type(n) is not int or n < 1):
        raise ValueError('Use distinct cases, first >= 0 and seeds >= 1')
    return dict(variant=variant, first=first, seeds_per_case=n, cases=sorted(names),
                source_sha256=digest(variant))


def expected(meta):
    return {(case, i) for case in meta['cases']
            for i in range(meta['first'], meta['first'] + meta['seeds_per_case'])}


def check_trial(row):
    case, seed = row['case'], row['seed']
    cfg = replace(CONFIGS[case], seed=seed)
    # Compare against JSON round-tripped tuples as lists.
    normalized = json.loads(json.dumps(row['config']))
    if type(seed) is not int or normalized != json.loads(json.dumps(asdict(cfg))):
        raise ValueError(f'Mismatched configuration for {case} seed {seed}')
    if type(row['success']) is not bool or row['success'] == bool(row['failure']):
        raise ValueError(f'Inconsistent verdict for {case} seed {seed}')
    if row['success'] and not (
        row['events'] and row['events'][-1]['stage'] == 'DONE'
        and row['first_contact_s'] is not None and not row['unexpected_contacts']
        and row['hold_s'] >= cfg.hold - 1e-6 and row['six_pad_s'] >= .99 * cfg.hold
        and row['longest_dropout_s'] <= .05 and row['max_slip_mm'] < 3
        and row['max_rotation_drift_deg'] < 2 and row['peak_normal_N'] <= cfg.max_force
        and row['min_joint_margin_rad'] >= 0 and row['test_impulse_Ns'] >= .28):
        raise ValueError(f'Invalid grasp success for {case} seed {seed}')


def read_batch(folder, *, complete=True, requested=None):
    """Validate a stored experiment, including the exact set of trial IDs."""
    folder = Path(folder)
    meta = json.loads((folder / 'manifest.json').read_text())
    reference = design(meta['variant'], meta['cases'], meta['first'], meta['seeds_per_case'])
    if any(meta.get(k) != v for k, v in reference.items()) or (
            requested is not None and requested != reference):
        raise ValueError(f'Controller source or experiment design changed in {folder}')
    raw = folder / 'trials.jsonl'
    payload = raw.read_bytes() if raw.exists() else b''
    if 'legacy_sha256' in meta:
        original = (PACKAGE / 'results/campaign/trials.jsonl').read_bytes()
        if (meta['variant'] != 'v1' or not payload.startswith(original) or
                hashlib.sha256(original).hexdigest() != meta['legacy_sha256']):
            raise ValueError('Copied V1 trials do not match the original campaign')
    if payload and not payload.endswith(b'\n'):
        raise ValueError(f'Incomplete last record in {raw} (restore or remove only that record)')
    todo = expected(meta)
    rows = []
    for line in payload.splitlines():
        row = json.loads(line)
        key = row['case'], row['seed']
        if key not in todo:
            raise ValueError(f'Duplicate or out-of-scope trial {key} in {raw}')
        if row.get('variant', 'v1') != meta['variant']:
            raise ValueError(f'Wrong controller variant for {key} in {raw}')
        check_trial(row)
        rows.append(row)
        todo.remove(key)
    if complete and todo:
        raise ValueError(f'Missing {len(todo)} trials in {folder}, use --resume')
    return meta, rows


def trial(variant, case, seed):
    cfg = replace(CONFIGS[case], seed=seed)
    if variant == 'v1':
        from vision_grasp.main import run
        result = run(cfg, verbose=False)
    else:
        from vision_grasp.v2 import run
        result = run(cfg, variant=variant, verbose=False)
    row = dict(result, case=case, seed=seed, variant=variant)
    check_trial(row)
    return row


def save(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, allow_nan=False, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def run_batch(folder, meta, workers=8, resume=False):
    from vision_grasp.evaluation.compare_versions import summarize
    if workers < 1:
        raise ValueError('workers must be positive')
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    manifest, raw = folder / 'manifest.json', folder / 'trials.jsonl'
    tag = meta['variant']
    # Serialize writers only. Sampling in worker processes remains concurrent.
    with raw.open('a', encoding='utf8') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if manifest.exists() or raw.stat().st_size:
            if not resume or not manifest.exists():
                raise ValueError(f'Choose a new --out or --resume the same experiment: {folder}')
            _, rows = read_batch(folder, complete=False, requested=meta)
        else:
            save(manifest, meta)
            rows = []
        todo = expected(meta) - {(r['case'], r['seed']) for r in rows}
        total = len(todo) + len(rows)
        print(f'{tag}: {len(rows)}/{total}, {workers} workers, {folder}', flush=True)
        if todo:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                jobs = [pool.submit(trial, tag, case, seed)
                        for case, seed in sorted(todo, key=lambda key: key[::-1])]
                try:
                    for future in as_completed(jobs):
                        # Infrastructure or numerical errors interrupt the run, never
                        # inflate the denominator with a fabricated control failure.
                        row = future.result()
                        stream.write(json.dumps(row, allow_nan=False, ensure_ascii=False) + '\n')
                        stream.flush()
                        rows.append(row)
                        if len(rows) % 20 == 0 or len(rows) == total:
                            print(f'{tag}: {len(rows)}/{total}', flush=True)
                finally:
                    for job in jobs:
                        job.cancel()
        _, rows = read_batch(folder, requested=meta)
        summary = summarize(rows)
        save(folder / 'summary.json', summary)
        print(tag, {k: (s['passed'], s['n']) for k, s in summary.items()}, flush=True)
        return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--variant', nargs='+', choices=VARIANTS, default=['full'])
    p.add_argument('--workers', type=int, default=min(8, os.cpu_count() or 1))
    p.add_argument('--cases', nargs='+', choices=CONFIGS,
                   help='defaults to the 12 main cases or v20 yaw1 for ablations')
    p.add_argument('--first', type=int, default=0)
    p.add_argument('--seeds', type=int, help='default 100 for v1/full, 10 for ablations')
    p.add_argument('--root', type=Path, default=BASE, help='parent of variant directories')
    p.add_argument('--out', type=Path, help='custom output directory for a single variant')
    p.add_argument('--resume', action='store_true')
    args = p.parse_args()
    if args.out and len(args.variant) > 1:
        p.error('Use --root for multiple variants')
    if len(set(args.variant)) != len(args.variant):
        p.error('Use distinct variants')
    for tag in args.variant:
        meta = design(tag, args.cases, args.first, args.seeds)
        run_batch(args.out or args.root / tag, meta, args.workers, args.resume)


if __name__ == '__main__':
    main()
