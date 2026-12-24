"""Reproducible success denominators. Use a fresh output directory per run."""
import argparse
import hashlib
import os
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from collections import defaultdict
from dataclasses import replace
from vision_grasp.main import run, Config
import numpy as np


def cases(stress=False):
    base = Config(detail=False)
    motion = dict(static=replace(base,velocity=(0.,)*3, rotation=(0.,)*3),
                  translation=replace(base,velocity=(0.,.005,0.),rotation=(0.,)*3),
                  rotation=replace(base,velocity=(0.,)*3,rotation=(0.,0.,np.deg2rad(.5))),
                  combined=base)
    if not stress:
        return motion
    return {
        'frequency10': replace(base,hz=10.),
        'frequency30': replace(base,hz=30.),
        'latency0': replace(base,delay=0.),
        'latency150': replace(base,delay=.15),
        'jitter': replace(base,delay=.08,jitter=.03,drop=.10),
        'occluded': replace(base,occlusions=((12.,12.5),(22.,22.2))),
        'noise1': replace(base,pos_std=.001,rot_std=np.deg2rad(.1)),
        'noise5': replace(base,pos_std=.005,rot_std=np.deg2rad(2.)),
        'ideal': replace(base,pos_std=0.,rot_std=0.),
        'v10': replace(motion['translation'],velocity=(0.,.010,0.)),
        'v20': replace(motion['translation'],velocity=(0.,.020,0.)),
        'roll1': replace(motion['rotation'],rotation=(np.deg2rad(1.),0.,0.)),
        'pitch05': replace(motion['rotation'],rotation=(0.,np.deg2rad(.5),0.)),
        'yaw1': replace(motion['rotation'],rotation=(0.,0.,np.deg2rad(1.))),
        'yaw3': replace(motion['rotation'],rotation=(0.,0.,np.deg2rad(3.))),
        'step2_5ms': replace(base,substeps=2),
        'step1ms': replace(base,substeps=5),
        'extended': replace(base,extended=True),
        'unreachable': replace(base,offset=(2.,0.,0.)),
        'blind': replace(base,drop=1.,timeout=1.)
    }


def trial(label, seed, cfg):
    try:
        r = run(replace(cfg,seed=seed))
    except Exception as exc:
        import traceback
        r = dict(success=False,failure=[repr(exc)],traceback=traceback.format_exc())
    return dict(case=label,seed=seed,**r)


def aggregate(data):
    groups = defaultdict(list)
    for entry in data:
        groups[entry['case']].append(entry)
    report = {}
    for name,group in sorted(groups.items()):
        successes = [r for r in group if r['success']]
        summary = {'n':len(group),'passed':len(successes),
                   'fraction':len(successes)/len(group),
                   'failed_seeds':[r['seed'] for r in group if not r['success']]}
        for key in ['max_slip_mm','max_rotation_drift_deg','peak_normal_N',
                    'max_base_deg','first_100ms_sum_normal_impulse_Ns','sim_s']:
            vals = [r[key] for r in successes]
            if vals:
                summary[key+'_success_p50_p95_max'] = np.percentile(vals,[50,95,100]).round(5).tolist()
        report[name]=summary
    return report


def digest():
    root = Path(__file__).resolve().parents[1]
    h = hashlib.sha256()
    # Original files in their V1 digest order. New V2 modules have a separate
    # manifest and must not affect verification of archived V1 trials.
    for name in Path(__file__).with_name('v1_sources.txt').read_text().splitlines():
        h.update((root/name).read_bytes())
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers',type=int,default=min(8,os.cpu_count() or 1))
    p.add_argument('--seeds',type=int,default=100)
    p.add_argument('--first',type=int,default=0)
    p.add_argument('--out',default='vision_grasp/results/campaign')
    p.add_argument('--stress',action='store_true')
    p.add_argument('--resume',action='store_true')
    args=p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True,exist_ok=True)
    raw = out/'trials.jsonl'
    configs = cases(args.stress)
    signature = digest()
    meta = {'source_sha256':signature,'stress':args.stress,'first':args.first,'seeds_per_case':args.seeds}
    manifest = out/'manifest.json'
    if raw.exists() and (not args.resume or json.loads(manifest.read_text()) != meta):
        p.error('Use a new --out, or --resume with identical configuration and code')
    manifest.write_text(json.dumps(meta,indent=2))
    data = [json.loads(line) for line in raw.read_text().splitlines()] if raw.exists() else []
    done = {(r['case'],r['seed']) for r in data}
    with ProcessPoolExecutor(max_workers=args.workers) as pool, raw.open('a') as logfile:
        jobs = [pool.submit(trial,label,seed,cfg)
                for seed in range(args.first,args.first+args.seeds)
                for label,cfg in configs.items() if (label,seed) not in done]
        for task in as_completed(jobs):
            r = task.result()
            data.append(r)
            logfile.write(json.dumps(r,allow_nan=False)+'\n')
            logfile.flush()
            if (len(data)%10==0 or not r['success']):
                print(len(data),r['case'],r['seed'],r['failure'],flush=True)
                (out/'summary.json').write_text(json.dumps(aggregate(data),indent=2))
    report = aggregate(data)
    (out/'summary.json').write_text(json.dumps(report,indent=2))
    print({k:(v['passed'],v['n']) for k,v in report.items()})


if __name__=='__main__':
    main()
