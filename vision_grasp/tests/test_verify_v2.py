"""Tiny, temporary archives. No simulation, captured files or active batches."""
from dataclasses import asdict, replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from vision_grasp.evaluation import benchmark_v2 as bench
from vision_grasp.evaluation import verify_v2 as audit
from vision_grasp.evaluation.compare_versions import compare, summarize, write_report


def example(tag, case='v20', seed=0):
    """A synthetic valid five-second capture or a clean negative control."""
    cfg = replace(bench.CONFIGS[case], seed=seed)
    success = case not in audit.NEGATIVE
    if success:
        events = [dict(t=t, stage=stage, reason='example') for t,stage in
                  [(9.,'APPROACH'),(10.,'CLOSE'),(11.,'HOLD'),(16.,'DONE')]]
        failure = []
    else:
        timeout = tag=='v1' and case=='blind'
        events = [] if timeout else [dict(t=.4, stage='ABORT', reason='refused')]
        failure = ['timeout or stopped in SEARCH' if timeout else 'refused',
                   'insufficient verified six-pad hold','disturbance not completed']
    return dict(variant=tag, case=case, seed=seed, config=asdict(cfg), events=events,
                success=success, failure=failure, early_contact=False,
                attempts=int(success), intercepts=int(success), receiver={},
                sim_s=events[-1]['t'] if events else cfg.timeout,
                hold_s=5. if success else 0., six_pad_s=5. if success else 0.,
                longest_dropout_s=0., min_hold_N=3. if success else None,
                first_contact_s=10.2 if success else None, peak_normal_N=4. if success else 0.,
                first_100ms_sum_normal_impulse_Ns=.9 if success else 0.,
                test_impulse_Ns=.30 if success else 0., max_slip_mm=.4 if success else 0.,
                max_rotation_drift_deg=.2 if success else 0., min_joint_margin_rad=.15,
                max_base_deg=.3, unexpected_contacts=[],
                gradient_updates=int(success and tag in ('full','no_mpc','redundancy')),
                forecast_checks=int(success and tag in ('full','no_mpc','guard')),
                mpc_updates=int(success and tag=='full'))


class TestOutcomes(unittest.TestCase):
    def test_timeout_is_not_an_active_abort(self):
        old = audit.check_episode(example('v1','blind'),'v1')
        new = audit.check_episode(example('full','blind'),'full')
        self.assertTrue(old['safe_refusal'] and not old['clean_abort'])
        self.assertTrue(new['clean_abort'] and not new['success'])
        row = example('full','unreachable')
        row['first_contact_s'] = .1
        row['early_contact'] = True
        row['failure'].append(audit.EARLY)
        with self.assertRaisesRegex(ValueError,'not safely refused'):
            audit.check_episode(row,'full')

    def test_done_is_not_sufficient(self):
        row = example('full')
        row['max_slip_mm'] = 3.
        with self.assertRaisesRegex(ValueError,'drift'):
            audit.check_episode(row,'full')
        row.update(success=False,failure=['excessive relative drift'])
        self.assertFalse(audit.check_episode(row,'full')['success'])

    def test_same_tick_contact_is_early(self):
        row = example('full')
        row['first_contact_s'] = 10.
        with self.assertRaisesRegex(ValueError,'premature contact'):
            audit.check_episode(row,'full')
        row.update(early_contact=True, success=False, failure=[audit.EARLY])
        self.assertTrue(audit.check_episode(row,'full')['early_contact'])

    def test_bad_metrics_and_mislabeled_control(self):
        for key,value in [('six_pad_s', 6.), ('min_hold_N', None), ('test_impulse_Ns', .1),
                          ('mpc_updates', 0), ('max_slip_mm', float('nan')), ('attempts', 0)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit.check_episode(dict(example('full'),**{key:value}),'full')


class TestArchives(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        # Keep the same pair structure with just five synthetic observations.
        mini = {'v1':(('v20','blind'),1),'full':(('v20','blind'),1),'no_mpc':(('v20',),1)}
        override = patch.dict(audit.STUDY,mini,clear=True)
        override.start()
        self.addCleanup(override.stop)
        for tag,(cases,n) in mini.items():
            folder = self.root/tag
            folder.mkdir()
            bench.save(folder/'manifest.json',bench.design(tag,cases,seeds=n))
            rows = [example(tag,case) for case in cases]
            (folder/'trials.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))
            bench.save(folder/'summary.json',summarize(rows))
        self.report,_ = compare(self.root)
        write_report(self.root,self.report)

    def test_complete_and_read_only(self):
        def contents():
            return {p:p.read_bytes() for p in self.root.rglob('*') if p.is_file()}
        before = contents()
        result = audit.verify(self.root)
        self.assertEqual(result['trials'],5)
        self.assertEqual(result['paired_with'],{'v1':3,'full':1})
        self.assertEqual(result['batches']['full']['grasp_trials'],1)
        self.assertEqual(result['batches']['v1']['active_aborts_negative'],0)
        self.assertEqual(contents(),before)

    def test_stale_summary_and_stale_comparisons(self):
        for filename in ('full/summary.json','comparison.json','comparison.csv'):
            with self.subTest(filename=filename):
                path = self.root/filename
                previous = path.read_bytes()
                path.write_bytes(previous.splitlines(keepends=True)[0] if filename.endswith('csv') else b'{}')
                with self.assertRaises(ValueError):
                    audit.verify(self.root)
                path.write_bytes(previous)

    def test_incomplete_or_duplicate_seed(self):
        raw = self.root/'full'/'trials.jsonl'
        one,two = raw.read_bytes().splitlines(keepends=True)
        for payload in (one, one+one, one+two.rstrip()):
            raw.write_bytes(payload)
            with self.assertRaises(ValueError):
                audit.verify(self.root,batch='full')

    def test_source_and_fixed_design(self):
        path = self.root/'v1'/'manifest.json'
        meta = audit.read(path)
        for changes in (dict(source_sha256='0'*64),dict(first=1),dict(seeds_per_case=2)):
            bench.save(path,dict(meta,**changes))
            with self.assertRaises(ValueError):
                audit.verify(self.root,batch='v1')


if __name__ == '__main__':
    unittest.main()
