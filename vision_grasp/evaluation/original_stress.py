"""Run or verify the same 20 scenarios and two seeds as V1's original pressure test."""
import argparse
from pathlib import Path
import json
from vision_grasp.evaluation.benchmark_v2 import BASE, design, run_batch, read_batch, save
from vision_grasp.evaluation.campaign import cases, digest
from vision_grasp.evaluation.compare_versions import paired, summarize
from vision_grasp.evaluation.verify_v2 import check_episode


def compare_stress(folder):
    names = sorted(cases(True))
    expected = design('full', cases=names, first=0, seeds=2)
    _, current = read_batch(folder, requested=expected)
    prior = BASE.parent/'stress'
    metadata = json.loads((prior/'manifest.json').read_text())
    if metadata != dict(source_sha256=digest(), first=0, stress=True, seeds_per_case=2):
        raise ValueError('V1 archive mismatch')
    baseline = [json.loads(row) for row in (prior/'trials.jsonl').read_text().splitlines()]
    if len(baseline)!=len(current):
        raise ValueError('Unexpected number of trials')
    result = dict(versus_v1=paired(baseline, current))
    if summarize(current)!=json.loads((folder/'summary.json').read_text()):
        raise ValueError('V2 summary mismatch')
    for name,group in (('v1',baseline),('full',current)):
        flags = [check_episode(row,name) for row in group]
        result[name] = dict(n=len(group), passed=sum(r['success'] for r in group),
                            clean_aborts=sum(r['clean_abort'] for r in flags),
                            early_contacts=sum(r['early_contact'] for r in flags),
                            failure_ids=sorted([r['case'], r['seed']] for r in group if not r['success']))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=BASE/'original_stress')
    p.add_argument('--run',action='store_true',help='run 40 cases in a fresh directory')
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--write',action='store_true',help='write the comparison JSON')
    args=p.parse_args()
    if args.run:
        run_batch(args.root, design('full', cases=sorted(cases(True)), seeds=2), workers=args.workers)
    result=compare_stress(args.root)
    file=args.root/'paired.json'
    if args.run or args.write:
        save(file,result)
    elif result!=json.loads(file.read_text()):
        raise ValueError('Pressure test report mismatch')
    for name in ('v1','full'):
        print(name,result[name])


if __name__=='__main__':
    main()
