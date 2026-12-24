"""Small deterministic fixtures for counting, integrity and offline export."""
from dataclasses import asdict, replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from vision_grasp.evaluation import benchmark_v2 as bench
from vision_grasp.evaluation.compare_versions import (
    compare, exact_p, paired, summarize, wilson)
from vision_grasp.evaluation.failure_analysis import classify
from vision_grasp.tools.build_comparison import build


def sample(seed, kind, case='v20'):
    cfg = replace(bench.CONFIGS[case], seed=seed)
    events = []

    def enter(t, stage, reason):
        events.append(dict(t=t, stage=stage, reason=reason))

    success = kind == 'ok'
    touch = None
    if success:
        enter(10., 'CLOSE', 'ready')
        enter(11., 'HOLD', 'contact')
        enter(16., 'DONE', 'done')
        touch = 10.2
    elif kind == 'early':
        touch = 7.
        enter(5., 'APPROACH', 'matched')
        enter(touch, 'RELEASE', 'premature contact')
        enter(13., 'ABORT', 'cannot synchronize')
    elif kind == 'abort':
        enter(1., 'ABORT', 'no solution')
    elif kind != 'timeout':
        raise ValueError(kind)
    reason = events[-1]['reason'] if events else 'timeout or stopped in SEARCH'
    return dict(case=case, seed=seed, config=json.loads(json.dumps(asdict(cfg))),
                events=events, success=success, failure=[] if success else [reason],
                first_contact_s=touch, peak_normal_N=4. if success else (9. if touch else 0.),
                hold_s=5. if success else 0., six_pad_s=5. if success else 0.,
                sim_s=events[-1]['t'] if events else cfg.timeout,
                max_slip_mm=.2 if success else 0., min_joint_margin_rad=.3,
                first_100ms_sum_normal_impulse_Ns=.8, max_base_deg=.5,
                unexpected_contacts=[], test_impulse_Ns=.3 if success else 0.,
                longest_dropout_s=0., max_rotation_drift_deg=.1 if success else 0.)


def store_batch(root, tag, kinds):
    folder = root / tag
    folder.mkdir()
    meta = bench.design(tag, ['v20'], seeds=len(kinds))
    bench.save(folder / 'manifest.json', meta)
    with (folder / 'trials.jsonl').open('w') as f:
        for i, kind in enumerate(kinds):
            f.write(json.dumps(dict(sample(i, kind), variant=tag)) + '\n')
    return folder, meta


class Semantics(unittest.TestCase):
    def test_protective_transition_is_not_final_failure(self):
        f = classify(sample(0, 'early'))
        self.assertEqual(f['trigger_stage'], 'APPROACH')
        self.assertEqual(f['trigger'], 'premature contact')
        self.assertEqual(f['terminal'], 'cannot synchronize')
        self.assertTrue(f['early_contact'] and f['aborted'])
        self.assertFalse(f['safe_refusal'] or f['clean_abort'])

    def test_first_close_uses_preceding_touch(self):
        x = sample(1, 'ok')
        self.assertFalse(classify(x)['early_contact'])
        self.assertTrue(classify(dict(x, first_contact_s=10.))['early_contact'])
        self.assertTrue(classify(dict(x, early_contact=True))['early_contact'])

    def test_no_contact_timeout_is_distinct_from_abort(self):
        x = classify(sample(0, 'timeout', 'blind'))
        self.assertTrue(x['safe_refusal'] and x['timeout'])
        self.assertFalse(x['aborted'] or x['clean_abort'])
        self.assertTrue(classify(sample(0, 'abort'))['clean_abort'])

    def test_all_trials_in_denominator_and_conditional_quality(self):
        rows = [sample(i, k) for i, k in enumerate(['early', 'ok', 'abort', 'timeout'])]
        s = summarize(rows)['v20']
        self.assertEqual(s['fraction'], .25)
        self.assertEqual(s['counts']['aborted'], 2)
        self.assertEqual(s['counts']['early_contact'], 1)
        self.assertEqual(s['metrics']['peak_normal_N']['n'], 2)
        self.assertEqual(s['metrics']['peak_normal_N']['p50'], 6.5)
        self.assertEqual(s['metrics']['max_slip_mm']['n'], 1)
        self.assertIsNone(summarize(rows[:1])['v20']['metrics']['max_slip_mm']['p50'])

    def test_planning_jobs_are_distinct_from_attempted_grasps(self):
        row = dict(sample(0, 'ok'), min_approach_sigma=.04, forecast_checks=3,
                   pause_ticks=12, max_approach_radial_mm=2.2,
                   planning_jobs=[dict(selected=None, rejected={'turn IK': 6}),
                                  dict(selected=dict(seed='old'), discarded=True),
                                  dict(selected=dict(seed='wrist'))])
        s = summarize([row])['v20']
        self.assertEqual(s['n'], 1)
        self.assertEqual(s['planning']['jobs'], 3)
        self.assertEqual(s['planning']['selected_branches'], {'wrist': 1})
        self.assertEqual(s['planning']['rejected_candidates'], {'turn IK': 6})
        self.assertEqual(s['metrics']['pause_s']['p50'], .06)
        self.assertEqual(s['metrics']['min_approach_sigma']['p50'], .04)

    def test_pairing_matches_the_seed_not_row_number(self):
        a = [sample(i, k) for i, k in enumerate(['ok', 'early', 'abort'])]
        b = [sample(2, 'ok'), sample(1, 'ok')]
        s = paired(a, b)['v20']
        self.assertEqual(s['seeds'], [1, 2])
        self.assertEqual(s['success']['only_b'], 2)
        self.assertEqual(s['success']['delta_pp'], 100)
        self.assertEqual(s['early_contact']['delta_pp'], -50)
        self.assertEqual(s['paired_delta']['peak_normal_N']['p50'], -5)
        self.assertEqual(s['paired_delta']['max_slip_mm']['n'], 0)
        self.assertRaises(ValueError, paired, a, [b[0], b[0]])
        self.assertRaises(ValueError, paired, a, [sample(4, 'ok')])
        b[0]['config']['drop'] = .2
        self.assertRaises(ValueError, paired, a, b)

    def test_inference(self):
        self.assertAlmostEqual(wilson(100, 100)[0], .96300650)
        self.assertAlmostEqual(wilson(0, 100)[1], .03699350)
        self.assertEqual(exact_p(0, 0), 1.)
        self.assertEqual(exact_p(2, 2), 1.)
        self.assertEqual(exact_p(10, 0), 2/1024)
        self.assertEqual(exact_p(0, 10), exact_p(10, 0))


class BatchIntegrity(unittest.TestCase):
    def test_design_defaults(self):
        self.assertEqual(len(bench.expected(bench.design('v1'))), 1200)
        self.assertEqual(len(bench.expected(bench.design('full'))), 1200)
        for tag in bench.ABLATIONS:
            self.assertEqual(len(bench.expected(bench.design(tag))), 20)
        self.assertRaises(ValueError, bench.design, 'v1', ['v10', 'v10'])
        self.assertRaises(ValueError, bench.design, 'v1', seeds=0)

    def test_resume_refuses_code_or_design_changes(self):
        with TemporaryDirectory() as tmp:
            folder, meta = store_batch(Path(tmp), 'v1', ['early', 'ok'])
            self.assertRaises(ValueError, bench.run_batch, folder, meta, 1)
            s = bench.run_batch(folder, meta, workers=1, resume=True)
            self.assertEqual(s['v20']['n'], 2)
            with patch.object(bench, 'digest', return_value='modified'):
                self.assertRaises(ValueError, bench.read_batch, folder)
            self.assertRaises(ValueError, bench.read_batch, folder,
                              requested=dict(meta, seeds_per_case=1))
            path = folder / 'trials.jsonl'
            first = path.read_bytes().splitlines(keepends=True)[0]
            path.write_bytes(first)
            self.assertRaises(ValueError, bench.read_batch, folder)
            self.assertEqual(len(bench.read_batch(folder, complete=False)[1]), 1)
            path.write_bytes(first*2)
            self.assertRaises(ValueError, bench.read_batch, folder, complete=False)
            path.write_bytes(first + b'{"seed":')
            self.assertRaises(ValueError, bench.read_batch, folder, complete=False)

    def test_reject_modified_config_or_invalid_success(self):
        good = sample(0, 'ok')
        bench.check_trial(dict(good, config=asdict(replace(bench.CONFIGS['v20'], seed=0))))
        self.assertRaises(ValueError, bench.check_trial, dict(good, hold_s=4.8))
        self.assertRaises(ValueError, bench.check_trial, dict(good, seed=7))

    def test_export_respects_ablation_subset(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            store_batch(root, 'v1', ['early', 'abort'])
            store_batch(root, 'full', ['ok', 'abort'])
            store_batch(root, 'guard', ['abort'])
            report, _ = compare(root)
            self.assertEqual(report['versus_full']['guard']['v20']['success']['only_a'], 1)
            html = build(root).read_text()
            raw = html.split('type="application/json">')[1].split('</script>')[0]
            payload = json.loads(raw)
            self.assertEqual(payload['groups']['guard'][0]['v20']['n'], 1)
            self.assertEqual(payload['groups']['full'][0]['v20']['n'], 2)
            self.assertTrue((root / 'comparison.csv').exists())
            self.assertNotIn('__DATA__', html)
            self.assertNotIn('https://', html)


if __name__ == '__main__':
    unittest.main()
